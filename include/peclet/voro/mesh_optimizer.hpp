/**
 * @file mesh_optimizer.hpp
 * \brief Energy-minimisation mesh optimiser over seed positions (pure Voronoi) and, optionally, the
 * power WEIGHTS (Laguerre) — moves the DOFs so the cells minimise a geometry energy. A
 * Surface-Evolver-style tool on the differentiable (power-)Voronoi geometry.
 *
 * Energy (this file): E = Σ_i γ (V_i − V_set,i)², driving cells to target volumes (V_set from an
 * SDF ⇒ refinement near solids). DOFs = seed positions x (3N) and, when Weighted, the power weights
 * w (N more). Pure Voronoi (Weighted=false) partitions space exactly ⇒ Σ V = box, so the energy is
 * well-posed with no floor; adding weights gives FULLER volume control (positions alone can only
 * partially reach a target).
 *
 * Gradient (published facet CSR — no cell rebuilds):
 *   ∂V_c/∂x_j = facetConnect_k ,  ∂V_c/∂x_c = −Σ_k facetConnect_k   (r_k = x_j − x_i),
 *   ∂V_c/∂w_c = Σ_k A_k/(2 d_k) ,  ∂V_c/∂w_j = −A_k/(2 d_k).
 * Newton–Raphson with the Gauss-Newton Hessian H = 2γ Σ_c (∇V_c)(∇V_c)ᵀ, ASSEMBLED as a scalar CSR
 * over the flattened DOFs, solved by CG with a Jacobi OR multicolour Gauss–Seidel preconditioner
 * (peclet::core::solver::greedyColoring); an Armijo line search on E completes the step.
 */
#ifndef PECLET_VORO_MESH_OPTIMIZER_HPP
#define PECLET_VORO_MESH_OPTIMIZER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <limits>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "peclet/core/solver/coloring.hpp"   // greedyColoring
#include "peclet/core/solver/graph_amg.hpp"  // smoothed-aggregation AMG (O(N) CG preconditioner)
#include "peclet/voro/energy/interface.hpp"  // rung A3: interfacial energy on the published view
#include "peclet/voro/ot_optimizer.hpp"      // OtResult + detail::toHostVec/toHostVecT
#include "peclet/voro/sdf.hpp"
#include "peclet/voro/tessellator.hpp"

namespace peclet::voro {

// CG preconditioner for the Gauss-Newton Hessian solve. Jacobi = O(N^4/3) (iterations grow with N);
// ColoredGS = a stronger single-level smoother; GraphAMG = smoothed-aggregation multigrid, the only
// one whose iteration count stays mesh-independent ⇒ an O(N) solve at large N (see
// peclet::core::solver::GraphAMG).
enum class Precond { Jacobi, ColoredGS, GraphAMG, SteepestDescent };

namespace detail {
/// One cell's objective pieces {energy, dE/dV, d²E/dV²} in meshVolumeOptimize.
struct VolumeCellTerm {
  double e, d1, d2;
};

/// The collapse barrier −μ log(V/V_ref), relaxed below V/V_ref = 0.1 to the matching quadratic so
/// a slightly infeasible start (V ≤ 0 from tessellation flicker) stays finite.
inline VolumeCellTerm volumeBarrierTerm(double V, double vref, double mu) {
  const double barEps = 0.1;
  VolumeCellTerm r{0.0, 0.0, 0.0};
  if (mu <= 0.0)
    return r;
  const double t = V / vref;
  if (t > barEps) {
    r.e = -mu * std::log(t);
    r.d1 = -mu / V;
    r.d2 = mu / (V * V);
  } else {
    const double dt = t - barEps, ie = 1.0 / barEps;
    r.e = mu * (-std::log(barEps) - dt * ie + 0.5 * dt * dt * ie * ie);
    r.d1 = mu * (-ie + dt * ie * ie) / vref;
    r.d2 = mu * ie * ie / (vref * vref);
  }
  return r;
}

/// The free energy e = −V_ref·log(V), relaxed below V = 0.1·V_ref to the matching quadratic.
inline VolumeCellTerm volumeFreeEnergyTerm(double V, double vref) {
  const double feMin = 0.1;
  VolumeCellTerm r{0.0, 0.0, 0.0};
  const double Vmin = feMin * vref, iv = 1.0 / Vmin;
  if (V > Vmin) {
    r.e = -vref * std::log(V);
    r.d1 = -vref / V;
    r.d2 = vref / (V * V);
  } else {
    const double dV = V - Vmin;
    r.e = -vref * (std::log(Vmin) + dV * iv - 0.5 * dV * dV * iv * iv);
    r.d1 = -vref * (iv - dV * iv * iv);
    r.d2 = vref * iv * iv;
  }
  return r;
}

/// The per-cell reference volumes `vsetIn` scaled to the box volume.
template <class Real>
std::vector<double> boxScaledVolumeTargets(const std::vector<Real>& vsetIn, const Real L[3],
                                           int N) {
  const double boxVol = (double)L[0] * L[1] * L[2];
  double sumVset = 0;
  for (int i = 0; i < N; ++i)
    sumVset += vsetIn[i];
  std::vector<double> vset(N);
  for (int i = 0; i < N; ++i)
    vset[i] = vsetIn[i] * (boxVol / sumVset);
  return vset;
}

/// Host copy of one tessellation build (volumes, the per-facet CSR) with the volume-error
/// diagnostics of meshVolumeOptimize.
struct VolumeMeshGeo {
  std::vector<double> vol, dvr, area, conn;
  std::vector<int> off, cnt;
  std::vector<peclet::voro::gid_t> nbr;
  double E = 0, maxErr = 0, meanErr = 0;
  long nBad = 0;
};

/// The objective of meshVolumeOptimize: the tessellation build, the per-cell volume gradient
/// stencil and the energies, over the live positions `pos` (the SDF wall term reads the seed).
template <class Real, bool Weighted, class Sdf>
struct VolumeMeshObjective {
  using Geo = VolumeMeshGeo;
  static constexpr bool kHasSdf = !std::is_same_v<Sdf, peclet::voro::NoSdf>;
  const std::vector<Real>& pos;
  Real Larr[3];
  int N, sw;
  const Sdf& sdf;
  std::vector<double> vset;
  bool freeEnergy;
  int nD;  // DOFs: [0,3N) positions 3i+d ; [3N,4N) weights 3N+i
  Kokkos::View<long*, peclet::core::MemSpace> gd;

  VolumeMeshObjective(const std::vector<Real>& pos_, const Real L[3], int N_, int sw_,
                      const Sdf& sdf_, std::vector<double> vset_, bool freeEnergy_)
      : pos(pos_)
      , Larr{L[0], L[1], L[2]}
      , N(N_)
      , sw(sw_)
      , sdf(sdf_)
      , vset(std::move(vset_))
      , freeEnergy(freeEnergy_)
      , nD(Weighted ? 4 * N_ : 3 * N_) {}

  int wdof(int i) const { return 3 * N + i; }

  /// The energy and the volume-error diagnostics of G against the targets.
  void diagnose(Geo& G) const {
    G.E = G.maxErr = G.meanErr = 0;
    G.nBad = 0;
    for (int i = 0; i < N; ++i) {
      const double e = G.vol[i] / vset[i] - 1.0;  // relative deviation from target (diagnostic)
      G.E += freeEnergy ? volumeFreeEnergyTerm(G.vol[i], vset[i]).e : e * e;
      G.maxErr = std::max(G.maxErr, std::fabs(e));
      G.meanErr += std::fabs(e);
      if (G.vol[i] <= 0.0)
        ++G.nBad;
    }
    G.meanErr /= N;
  }

  void build(const std::vector<Real>& x, const std::vector<Real>& w, Geo& G) const {
    using MemSpace = peclet::core::MemSpace;
    Kokkos::View<Real*, MemSpace> dpos("mo.pos", 3 * N), dw;
    Kokkos::deep_copy(dpos, Kokkos::View<const Real*, Kokkos::HostSpace>(x.data(), 3 * N));
    if constexpr (Weighted) {
      dw = Kokkos::View<Real*, MemSpace>("mo.w", N);
      Kokkos::deep_copy(dw, Kokkos::View<const Real*, Kokkos::HostSpace>(w.data(), N));
    }
    auto res = buildTessellation<Real, Weighted, Sdf>(dpos, dw, N, Larr, sw, N, gd, sdf, true);
    G.vol = detail::toHostVec<Real>(res.view.cellVolume);
    G.dvr = detail::toHostVec<Real>(res.view.facetConnect);
    G.area = detail::toHostVec<Real>(res.view.facetArea);
    G.conn = detail::toHostVec<Real>(res.view.facetConnVec);
    G.off = detail::toHostVecT<int>(res.view.cellFacetOffset);
    G.cnt = detail::toHostVecT<int>(res.view.cellFacetCount);
    G.nbr = detail::toHostVecT<peclet::voro::gid_t>(res.view.facetNeighbor);
    diagnose(G);
  }

  // Renormalise the targets to the ACTUAL total cell volume from the first build — the box volume
  // for a pure/periodic Voronoi partition, but the FLUID volume when an SDF clips the cells against
  // a solid (seeds meshing a pore space). Targeting the box volume there makes every target
  // ~1/porosity too large, so the gradient is dominated by an unachievable uniform-growth mode and
  // the line search rejects every step. For NoSdf the total is the box volume ⇒ this is an exact
  // no-op (sc == 1).
  void renormaliseTargets(Geo& G) {
    double totVol = 0.0, sVset = 0.0;
    for (int i = 0; i < N; ++i) {
      totVol += G.vol[i];
      sVset += vset[i];
    }
    const double sc = (sVset > 0.0) ? totVol / sVset : 1.0;
    for (int i = 0; i < N; ++i)
      vset[i] *= sc;
    diagnose(G);
  }

  // Per-cell sparse gradient ∇V_c over the DOFs (dof index, value). Positions from facetConnect,
  // weights from A/(2d). `Rc` scales it into the objective gradient / Hessian rank-1 update.
  void stencil(const Geo& G, int c, std::vector<std::pair<int, double>>& st) const {
    st.clear();
    const int nF = (int)G.nbr.size();
    double sx = 0, sy = 0, sz = 0, sw2 = 0;
    for (int f = G.off[c]; f < G.off[c] + G.cnt[c] && f < nF; ++f) {
      const long j = (long)G.nbr[f];
      if (j < 0 || j >= N)
        continue;
      const double dx = G.dvr[3 * f], dy = G.dvr[3 * f + 1], dz = G.dvr[3 * f + 2];
      st.emplace_back(3 * (int)j, dx);
      st.emplace_back(3 * (int)j + 1, dy);
      st.emplace_back(3 * (int)j + 2, dz);
      sx -= dx;
      sy -= dy;
      sz -= dz;
      if constexpr (Weighted) {
        const double A =
            std::sqrt(G.area[3 * f] * G.area[3 * f] + G.area[3 * f + 1] * G.area[3 * f + 1] +
                      G.area[3 * f + 2] * G.area[3 * f + 2]);
        const double d =
            std::sqrt(G.conn[3 * f] * G.conn[3 * f] + G.conn[3 * f + 1] * G.conn[3 * f + 1] +
                      G.conn[3 * f + 2] * G.conn[3 * f + 2]);
        const double wgt = (d > 0) ? A / (2 * d) : 0;
        st.emplace_back(wdof((int)j), -wgt);
        sw2 += wgt;
      }
    }
    // SDF WALL-FACET term of ∂V_c/∂x_c (pore-space meshing). dV/dn for a facet is its outward area
    // vector, which the tessellator already publishes (facetArea) for the wall facets of its own
    // EXACT clipped cell — no cell rebuild. Sum those into gw = Σ_wall A_k û_k, then chain through
    // the seed-foot wall model n_wall(x) = −φ(x)·û, û = ∇φ/|∇φ|: dn = −∇φ (dx·∇φ)/|∇φ|² (+ a
    // curvature term ∝ ∇²φ for a curved wall). This is exactly addSdfWallForce's Jacobian J_wallᵀ
    // evaluated at the seed. Added into the own-seed force (sx,sy,sz) so the Gauss-Newton outer
    // product stays consistent. Guarded to the SDF case (NoSdf has no eval / no wall facets).
    if constexpr (kHasSdf) {
      // gw = Σ_wall (dV/dn_k) = Σ of the published wall-facet outward area vectors (facetArea).
      double gw[3] = {0, 0, 0};
      for (int f = G.off[c]; f < G.off[c] + G.cnt[c] && f < nF; ++f)
        if (G.nbr[f] == kBoundaryFacet) {  // wall facet (SDF cut); box faces are −1, real nbrs ≥ 0
          gw[0] += G.area[3 * f];
          gw[1] += G.area[3 * f + 1];
          gw[2] += G.area[3 * f + 2];
        }
      // Rung A3: the shared seed-foot chain (sdf.hpp::sdfWallChain — foot vector n = −φ∇φ/|∇φ|²,
      // |∇φ|-independent leading term + the φ/|∇φ| curvature term); same arithmetic as before.
      {
        double fw[3] = {0.0, 0.0, 0.0};
        sdfWallChain<Real>(sdf, pos[3 * c], pos[3 * c + 1], pos[3 * c + 2], gw, fw);
        sx += fw[0];
        sy += fw[1];
        sz += fw[2];
      }
    }
    st.emplace_back(3 * c, sx);
    st.emplace_back(3 * c + 1, sy);
    st.emplace_back(3 * c + 2, sz);
    if constexpr (Weighted)
      st.emplace_back(wdof(c), sw2);
  }

  double barrierE(const Geo& G, double mu) const {
    if (freeEnergy || mu <= 0.0)
      return 0.0;  // free-energy mode carries its own collapse resistance
    double b = 0.0;
    for (int i = 0; i < N; ++i)
      b += volumeBarrierTerm(G.vol[i], vset[i], mu).e;
    return b;
  }
};

/// The objective gradient g and the Gauss-Newton Hessian rows (when useHessian) at G.
template <class Obj>
void assembleGaussNewton(const Obj& P, const VolumeMeshGeo& G, double muCur, bool useHessian,
                         std::vector<double>& g, std::vector<std::unordered_map<int, double>>& row,
                         std::vector<std::pair<int, double>>& st) {
  for (int c = 0; c < P.N; ++c) {
    // Relative energy E = Σ (V_c/V_ref − 1)²: residual r_c = V_c/V_ref − 1, so the objective
    // gradient picks up ∇V_c with coefficient Rc = 2 r_c/V_ref and the Gauss-Newton rank-1 weight
    // is Hw = 2/V_ref². (V_ref = vset, renormalised to the total cell volume above; per-cell so a
    // graded V_ref is a drop-in.) The log-barrier adds ∂(−μ log V_c)/∂V_c = −μ/V_c to Rc and the
    // GN term +μ/V_c² to Hw (both ∝ ∇V_c, so they ride the same stencil).
    double Rc, Hw;
    if (P.freeEnergy) {  // e=−V_ref log V ⇒ dE/dV=−V_ref/V (the pressure), GN weight V_ref/V²
      const auto fc = volumeFreeEnergyTerm(G.vol[c], P.vset[c]);
      Rc = fc.d1;
      Hw = fc.d2;
    } else {
      Rc = 2.0 * (G.vol[c] / P.vset[c] - 1.0) / P.vset[c];
      Hw = 2.0 / (P.vset[c] * P.vset[c]);
      if (muCur > 0.0) {
        const auto bc = volumeBarrierTerm(G.vol[c], P.vset[c], muCur);
        Rc += bc.d1;  // add the (relaxed) barrier's dE/dV and GN Hessian weight d²E/dV²
        Hw += bc.d2;
      }
    }
    P.stencil(G, c, st);
    for (auto& [a, va] : st) {
      g[a] += Rc * va;
      if (useHessian) {
        auto& ra = row[a];
        for (auto& [b, vb] : st)
          ra[b] += Hw * va * vb;
      }
    }
  }
}

/// FD-validate the objective gradient g (one position DOF, and one weight DOF when Weighted).
template <class Real, bool Weighted, class Sdf>
void printGradientFdCheck(const VolumeMeshObjective<Real, Weighted, Sdf>& P,
                          const std::vector<Real>& weight, const std::vector<double>& g,
                          double muCur) {
  const auto& pos = P.pos;
  const int N = P.N;
  const int d = 3 * (N / 2);
  const double h = 1e-7;
  std::vector<Real> xp = pos, wp = weight;
  VolumeMeshGeo Gp, Gm;
  xp[d] += (Real)h;
  P.build(xp, wp, Gp);
  xp[d] -= (Real)(2 * h);
  P.build(xp, wp, Gm);
  std::printf("      FD dE/dx_%d: analytic=%.4e fd=%.4e\n", d, g[d],
              ((Gp.E + P.barrierE(Gp, muCur)) - (Gm.E + P.barrierE(Gm, muCur))) / (2 * h));
  if constexpr (Weighted) {  // also validate a weight-DOF gradient
    const int dw = P.wdof(N / 3);
    std::vector<Real> wq = weight;
    wq[N / 3] += (Real)h;
    VolumeMeshGeo Gwp, Gwm;
    P.build(pos, wq, Gwp);
    wq[N / 3] -= (Real)(2 * h);
    P.build(pos, wq, Gwm);
    std::printf("      FD dE/dw_%d: analytic=%.4e fd=%.4e\n", N / 3, g[dw],
                (Gwp.E - Gwm.E) / (2 * h));
  }
}

/// The Gauss-Newton Hessian as CSR: Hcol/Hval incl. the diagonal, Hdiag separate, and the
/// off-diagonal pattern (ostart/onbr) for colouring.
struct HessianCsr {
  std::vector<peclet::core::Index> Hstart, Hcol, ostart, onbr;
  std::vector<double> Hval, Hdiag;
};

inline HessianCsr flattenHessianRows(const std::vector<std::unordered_map<int, double>>& row,
                                     int nD) {
  using peclet::core::Index;
  HessianCsr H;
  auto& Hstart = H.Hstart;
  auto& Hcol = H.Hcol;
  auto& ostart = H.ostart;
  auto& onbr = H.onbr;
  auto& Hval = H.Hval;
  auto& Hdiag = H.Hdiag;
  Hstart.assign(nD + 1, 0);
  ostart.assign(nD + 1, 0);
  Hdiag.assign(nD, 0.0);
  for (int i = 0; i < nD; ++i) {
    Hstart[i] = (Index)Hcol.size();
    ostart[i] = (Index)onbr.size();
    for (auto& [j, v] : row[i]) {
      Hcol.push_back(j);
      Hval.push_back(v);
      if (j == i)
        Hdiag[i] = v;
      else
        onbr.push_back(j);
    }
  }
  Hstart[nD] = (Index)Hcol.size();
  ostart[nD] = (Index)onbr.size();
  return H;
}

/// The CG preconditioner z ≈ H⁻¹ r: Jacobi, symmetric multicolour Gauss–Seidel, or one V-cycle
/// of smoothed-aggregation AMG.
struct HessianPreconditioner {
  using Index = peclet::core::Index;
  const HessianCsr& H;
  int nD;
  Precond prec;
  peclet::core::solver::Coloring col;
  std::vector<Index> colIdxHost;
  peclet::core::solver::GraphAMG amg;

  HessianPreconditioner(const HessianCsr& H_, int nD_, Precond prec_, int ndofPerNode)
      : H(H_), nD(nD_), prec(prec_) {
    const auto& Hstart = H.Hstart;
    const auto& Hcol = H.Hcol;
    const auto& Hval = H.Hval;
    if (prec == Precond::ColoredGS) {
      col = peclet::core::solver::greedyColoring(H.ostart, H.onbr, (Index)nD);
      colIdxHost = detail::toHostVecT<Index>(col.idx);
    }
    // Smoothed-aggregation AMG: rebuilt each Newton step (H moves with the geometry) from the
    // same assembled Hessian CSR. Nodal aggregation over the 3-DOF-per-seed position blocks (the
    // weighted path segregates the N weight DOFs after the 3N positions, so it falls back to
    // scalar aggregation, s=1 — correct, just not block-aware; a block-aware weighted variant is
    // a later refinement). One V-cycle per CG iteration keeps the iteration count flat as N
    // grows.
    if (prec == Precond::GraphAMG) {
      peclet::core::solver::HostCsrOp Aop;
      Aop.n = nD;
      Aop.diag = H.Hdiag;
      Aop.start.assign((std::size_t)nD + 1, 0);
      for (int i = 0; i < nD; ++i) {
        for (Index k = Hstart[i]; k < Hstart[i + 1]; ++k)
          if (Hcol[k] != i) {
            Aop.nbr.push_back(Hcol[k]);
            Aop.coef.push_back(Hval[k]);
          }
        Aop.start[(std::size_t)i + 1] = (Index)Aop.nbr.size();
      }
      peclet::core::solver::AmgParams ap;
      ap.ndofPerNode = ndofPerNode;
      amg.build(Aop, ap);
    }
  }

  // symmetric multicolour Gauss–Seidel (forward + backward sweep), z = 0 start.
  void colouredGaussSeidel(const std::vector<double>& r, std::vector<double>& z) const {
    const auto& Hstart = H.Hstart;
    const auto& Hcol = H.Hcol;
    const auto& Hval = H.Hval;
    const auto& Hdiag = H.Hdiag;
    std::fill(z.begin(), z.end(), 0.0);
    auto sweep = [&](bool forward) {
      for (int ci = 0; ci < col.nColors; ++ci) {
        const int cc = forward ? ci : col.nColors - 1 - ci;
        for (Index t = col.hStart[cc]; t < col.hStart[cc + 1]; ++t) {
          const Index i = colIdxHost[t];
          double s = r[i];
          for (Index k = Hstart[i]; k < Hstart[i + 1]; ++k)
            if (Hcol[k] != i)
              s -= Hval[k] * z[Hcol[k]];
          if (std::fabs(Hdiag[i]) > 1e-30)
            z[i] = s / Hdiag[i];
        }
      }
    };
    sweep(true);
    sweep(false);
  }

  void apply(const std::vector<double>& r, std::vector<double>& z) {
    const auto& Hdiag = H.Hdiag;
    if (prec == Precond::Jacobi) {
      for (int i = 0; i < nD; ++i)
        z[i] = std::fabs(Hdiag[i]) > 1e-30 ? r[i] / Hdiag[i] : r[i];
      return;
    }
    if (prec == Precond::GraphAMG) {
      amg.apply(r, z);
      return;
    }
    colouredGaussSeidel(r, z);
  }
};

/// Solve H dq = −g by preconditioned CG (at most cgIters iterations); rz0/rz report the
/// preconditioned residual at the start and the end.
inline void solveGaussNewtonCg(const std::vector<std::unordered_map<int, double>>& row,
                               Precond prec, int cgIters, int ndofPerNode,
                               const std::vector<double>& g, std::vector<double>& dq, double& rz0,
                               double& rz) {
  using peclet::core::Index;
  const int nD = (int)g.size();
  const HessianCsr H = flattenHessianRows(row, nD);
  auto matvec = [&](const std::vector<double>& v, std::vector<double>& out) {
    for (int i = 0; i < nD; ++i) {
      double s = 0;
      for (Index k = H.Hstart[i]; k < H.Hstart[i + 1]; ++k)
        s += H.Hval[k] * v[H.Hcol[k]];
      out[i] = s;
    }
  };
  HessianPreconditioner precond(H, nD, prec, ndofPerNode);

  // Jacobi-/GS-preconditioned CG for H dq = −g.
  std::fill(dq.begin(), dq.end(), 0.0);
  std::vector<double> rr(nD), z(nD), p(nD), Ap(nD);
  for (int i = 0; i < nD; ++i)
    rr[i] = -g[i];
  precond.apply(rr, z);
  p = z;
  rz = 0;
  for (int i = 0; i < nD; ++i)
    rz += rr[i] * z[i];
  rz0 = rz;
  for (int k = 0; k < cgIters && rz > 1e-18 * rz0; ++k) {
    matvec(p, Ap);
    double pAp = 0;
    for (int i = 0; i < nD; ++i)
      pAp += p[i] * Ap[i];
    if (pAp <= 0)
      break;
    const double a = rz / pAp;
    for (int i = 0; i < nD; ++i) {
      dq[i] += a * p[i];
      rr[i] -= a * Ap[i];
    }
    precond.apply(rr, z);
    double rzn = 0;
    for (int i = 0; i < nD; ++i)
      rzn += rr[i] * z[i];
    const double beta = rzn / rz;
    for (int i = 0; i < nD; ++i)
      p[i] = z[i] + beta * p[i];
    rz = rzn;
  }
}

/// Armijo backtracking on the TOTAL energy E + barrier along dq; on acceptance pos (and weight),
/// G hold the new state. Returns whether a step was accepted; alpha is the last step length tried.
template <class Real, bool Weighted, class Sdf>
bool armijoBacktrack(const VolumeMeshObjective<Real, Weighted, Sdf>& P, std::vector<Real>& pos,
                     std::vector<Real>& weight, VolumeMeshGeo& G, const std::vector<double>& g,
                     const std::vector<double>& dq, double muCur, double& alpha) {
  const int N = P.N, nD = P.nD;
  constexpr bool kHasSdf = VolumeMeshObjective<Real, Weighted, Sdf>::kHasSdf;
  auto pack = [&](const std::vector<Real>& x, const std::vector<Real>& w, std::vector<Real>& q) {
    q.assign(x.begin(), x.end());
    if constexpr (Weighted)
      q.insert(q.end(), w.begin(), w.end());
  };
  auto unpack = [&](const std::vector<Real>& q, std::vector<Real>& x, std::vector<Real>& w) {
    x.assign(q.begin(), q.begin() + 3 * N);
    if constexpr (Weighted)
      w.assign(q.begin() + 3 * N, q.end());
  };
  double gdq = 0;
  for (int i = 0; i < nD; ++i)
    gdq += g[i] * dq[i];
  const double Ecur = G.E + P.barrierE(G, muCur);
  std::vector<Real> q, qtry, xt, wt;
  pack(pos, weight, q);
  alpha = 1.0;
  bool accepted = false;
  VolumeMeshGeo Gt;
  for (int bt = 0; bt < 24; ++bt) {
    qtry.resize(nD);
    for (int i = 0; i < nD; ++i)
      qtry[i] = q[i] + (Real)(alpha * dq[i]);
    unpack(qtry, xt, wt);
    P.build(xt, wt, Gt);
    const double Etry = Gt.E + P.barrierE(Gt, muCur);
    // Validity gate. With the barrier on (μ>0) a collapsed trial has Etry=+∞ ⇒ rejected by
    // isfinite, so feasibility (all V>0) is enforced automatically. With no barrier: NoSdf
    // requires nBad==0; the SDF-without-barrier case accepts on the energy decrease alone.
    const bool cellsValid =
        (muCur > 0.0) ? std::isfinite(Etry) : (kHasSdf ? std::isfinite(Gt.E) : (Gt.nBad == 0));
    if (cellsValid && Etry <= Ecur + 1e-4 * alpha * gdq) {
      pos = xt;
      if constexpr (Weighted)
        weight = wt;
      G = Gt;
      accepted = true;
      break;
    }
    alpha *= 0.5;
  }
  return accepted;
}
}  // namespace detail

/**
 * Minimise the DIMENSIONLESS relative volume energy E = Σ (V_i/V_ref,i − 1)² by damped Gauss-Newton
 * over positions (and weights when Weighted). `vsetIn` is the per-cell reference volume V_ref (may
 * be non-uniform — spatially-graded refinement); it is renormalised to the actual total cell volume
 * so the residual has zero mean and E → 0 is achievable. `pos` (3N) and `weight` (N; used only when
 * Weighted) are updated in place.
 *
 * NOTE: with an SDF the per-cell volume gradient still uses only the published seed-seed
 * facetConnect (it omits the SDF wall-facet term), so pore-space meshing does not yet fully
 * equalise — the wall gradient needs to be produced inside the tessellator (see the study in
 * tests/kokkos/bench_mesh_optimizer).
 *
 * @param prec     Jacobi / ColoredGS / GraphAMG CG preconditioner.
 * @param cgIters  inner CG iterations per Newton step; @param tol on the gradient ∞-norm.
 */
template <class Real, bool Weighted = false, class Sdf = NoSdf>
OtResult meshVolumeOptimize(std::vector<Real>& pos, std::vector<Real>& weight,
                            const std::vector<Real>& vsetIn, const Real L[3], int N, int sw,
                            const Sdf& sdf, int maxNewton, Real tol,
                            int cgIters = kOptimizerCgIters, Precond prec = Precond::Jacobi,
                            bool verbose = false, Real muBarrier = 0,
                            Real muDecay = (Real)kBarrierDecay, bool freeEnergy = false) {
  using Geo = detail::VolumeMeshGeo;
  // Per-cell objective pieces {energy, dE/dV, d²E/dV²}. Two modes (chosen by `freeEnergy`):
  //  • default: relative energy (V/V_ref−1)² (volumeBarrierTerm = the collapse barrier, added with
  //    weight μ).
  //  • free-energy: e = −V_ref·log(V) (volumeFreeEnergyTerm), pressure V_ref/V equalises to
  //    V∝V_ref and −log V resists collapse on its own. Both relax below a small V (matching
  //    quadratic) so a slightly infeasible start (V≤0 from tessellation flicker) stays finite and
  //    is driven feasible.
  detail::VolumeMeshObjective<Real, Weighted, Sdf> P(
      pos, L, N, sw, sdf, detail::boxScaledVolumeTargets(vsetIn, L, N), freeEnergy);
  const int nD = P.nD;

  Geo G;
  P.build(pos, weight, G);
  P.renormaliseTargets(G);

  OtResult R;
  std::vector<double> g(nD), dq(nD);
  std::vector<std::pair<int, double>> st;
  const bool useHessian = (prec != Precond::SteepestDescent);
  for (int it = 0; it < maxNewton; ++it) {
    // Barrier-continuation weight for this Newton step: μ_it = μ0·decay^it → 0 (free-energy mode
    // carries its own collapse resistance, so no separate barrier).
    const double muCur = freeEnergy ? 0.0 : (double)muBarrier * std::pow((double)muDecay, it);
    // gradient + assembled Gauss-Newton Hessian (rows as maps → CSR).
    std::fill(g.begin(), g.end(), 0.0);
    std::vector<std::unordered_map<int, double>> row(nD);
    detail::assembleGaussNewton(P, G, muCur, useHessian, g, row, st);
    double gnorm = 0;
    for (int i = 0; i < nD; ++i)
      gnorm = std::max(gnorm, std::fabs(g[i]));

    if (verbose && it == 0)  // FD-validate the objective gradient (one DOF)
      detail::printGradientFdCheck(P, weight, g, muCur);

    R.iters = it;
    R.maxVolErr = G.maxErr;
    R.meanVolErr = G.meanErr;
    R.nEmpty = G.nBad;
    if (verbose)
      std::printf("  [vmesh] iter %2d  E=%.4e maxVolErr=%.3e gnorm=%.3e nBad=%ld mu=%.2e\n", it,
                  G.E, G.maxErr, gnorm, G.nBad, muCur);
    if (gnorm < tol) {
      R.converged = true;
      break;
    }

    // Search direction. Steepest descent uses dq = −g directly (the "volume-pressure" force
    // −Σ_c (∂E/∂V_c)∇V_c) — a guaranteed descent direction, no Hessian solve, robust where the
    // rank-deficient Gauss-Newton Hessian sends Newton into infeasible territory. Otherwise solve
    // H dq = −g by preconditioned CG.
    double rz0 = 0, rz = 0;  // (reported in the verbose line below; set on the CG path)
    if (!useHessian) {
      for (int i = 0; i < nD; ++i)
        dq[i] = -g[i];
    } else {
      detail::solveGaussNewtonCg(row, prec, cgIters, Weighted ? 1 : 3, g, dq, rz0, rz);
    }

    double alpha = 1.0;
    const bool accepted = detail::armijoBacktrack(P, pos, weight, G, g, dq, muCur, alpha);
    if (verbose)
      std::printf("      prec=%s cg rz %.2e->%.2e  alpha=%.4f\n",
                  prec == Precond::Jacobi ? "jac" : "cgs", rz0, rz, alpha);
    if (!accepted)
      break;
  }
  return R;
}

// ================================================================================================
// Interfacial-energy optimiser (Surface-Evolver-style) — move seed positions to minimise the total
// area of the faces between cells of DIFFERENT type: E = Σ_{f: type_i≠type_j} σ A_f. A two-phase
// interface-tension minimiser (foam/emulsion coarsening).
//
// The face-area gradient ∂A_f/∂x is not published, so each cell is RECONSTRUCTED as a ConvexCell
// from its facet neighbours and the validated per-triangle area-Jacobian geomVolumeAreaGrad is
// gathered into ∂A_k/∂n_l, then routed to positions by chainToDofs<Voronoi>. Steepest descent with
// an Armijo line search on E. Host (the oracle per docs/DEVICE_RESIDENCY_PLAN.md); the device port
// mirrors the volume path (assemble on device, reuse the same reconstruction kernel per cell).
// ================================================================================================
namespace detail {
/// interfaceGradReconstruct: gather cell c's real neighbours from the published CSR, sort them by
/// (min-image) distance and reconstruct the cell from them.
template <class Real, class RCell>
void reconstructCellFromNeighbours(RCell& cell, const std::vector<Real>& x, int c,
                                   const std::vector<int>& off, const std::vector<int>& cnt,
                                   const std::vector<peclet::voro::gid_t>& nbr, const Real L[3],
                                   int N) {
  const Real Larr[3] = {L[0], L[1], L[2]}, Lh[3] = {L[0] / 2, L[1] / 2, L[2] / 2};
  const int nF = (int)nbr.size();
  // gather + sort real neighbours by distance (min-image) → reconstruct the cell.
  std::vector<std::array<Real, 4>> nb;  // dist², rx, ry, rz
  std::vector<int> ids;
  for (int f = off[c]; f < off[c] + cnt[c] && f < nF; ++f) {
    const long j = (long)nbr[f];
    if (j < 0 || j >= N)
      continue;
    Real r[3];
    for (int d = 0; d < 3; ++d) {
      Real rr = x[3 * j + d] - x[3 * c + d];
      rr = rr > Lh[d] ? rr - L[d] : (rr < -Lh[d] ? rr + L[d] : rr);
      r[d] = rr;
    }
    nb.push_back({r[0] * r[0] + r[1] * r[1] + r[2] * r[2], r[0], r[1], r[2]});
    ids.push_back((int)j);
  }
  const int M = (int)ids.size();
  std::vector<int> ord(M);
  for (int i = 0; i < M; ++i)
    ord[i] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return nb[a][0] < nb[b][0]; });
  std::vector<Real> rx(M), ry(M), rz(M);
  std::vector<int> id2(M);
  for (int i = 0; i < M; ++i) {
    rx[i] = nb[ord[i]][1];
    ry[i] = nb[ord[i]][2];
    rz[i] = nb[ord[i]][3];
    id2[i] = ids[ord[i]];
  }
  buildConvexCell(cell, Larr, rx.data(), ry.data(), rz.data(), id2.data(), M);
}

/// interfaceGradReconstruct: per-face area magnitudes Ag[k] and the area Jacobian
/// dA[k][l][cc] = ∂A_k/∂n_l of a reconstructed cell, gathered over its live triangles.
template <class RCell>
void gatherFaceAreaJacobian(RCell& cell, std::vector<double>& Ag, std::vector<double>& dA) {
  const int np = cell.np;
  for (int t = 0; t < cell.nt; ++t) {
    if (!cell.alive[t])
      continue;
    int pl[3];
    double cb[3], gr[3][3][3];
    cell.geomVolumeAreaGrad(t, pl, cb, gr);
    for (int ii = 0; ii < 3; ++ii) {
      Ag[pl[ii]] += cb[ii];
      for (int jj = 0; jj < 3; ++jj)
        for (int cc = 0; cc < 3; ++cc)
          dA[((size_t)pl[ii] * np + pl[jj]) * 3 + cc] += gr[ii][jj][cc];
    }
  }
}

/// interfaceGradReconstruct: route ∂E_c/∂n_l (gn) → positions (self + neighbours) and scatter
/// into g.
template <class Real, class RCell>
void scatterPlaneGradient(RCell& cell, const std::vector<Real>& x, int c, int N, const Real L[3],
                          const std::vector<double>& gn, std::vector<double>& g) {
  const int np = cell.np;
  double gx[kPoreMaxPlanes], gy[kPoreMaxPlanes], gz[kPoreMaxPlanes];
  for (int l = 0; l < np; ++l) {
    gx[l] = gn[3 * l];
    gy[l] = gn[3 * l + 1];
    gz[l] = gn[3 * l + 2];
  }
  const double seed3[3] = {(double)x[3 * c], (double)x[3 * c + 1], (double)x[3 * c + 2]};
  double fSelf[3], fwSelf, fnx[kPoreMaxPlanes], fny[kPoreMaxPlanes], fnz[kPoreMaxPlanes],
      fwn[kPoreMaxPlanes];
  chainToDofs<Voronoi>(cell, seed3, (const double*)nullptr, 0.0, (const double*)nullptr,
                       (double)L[0], gx, gy, gz, fSelf, fwSelf, fnx, fny, fnz, fwn);
  g[3 * c] += fSelf[0];
  g[3 * c + 1] += fSelf[1];
  g[3 * c + 2] += fSelf[2];
  for (int l = 0; l < np; ++l) {
    const int j = cell.pnbr[l];
    if (j < 0 || j >= N)
      continue;
    g[3 * j] += fnx[l];
    g[3 * j + 1] += fny[l];
    g[3 * j + 2] += fnz[l];
  }
}

/// The pre-A3 interfacial energy + gradient: rebuild the tessellation, then RECONSTRUCT every cell
/// as a ConvexCell from its published neighbours and gather geomVolumeAreaGrad + chainToDofs on
/// the host. Kept as the ORACLE for the published-Jacobian path (tests/kokkos/test_energy_layer);
/// interfaceMinimize itself no longer uses it.
template <class Real, class Sdf>
void interfaceGradReconstruct(const std::vector<Real>& x, const std::vector<int>& type,
                              double sigma, const Real L[3], int N, int sw, const Sdf& sdf,
                              std::vector<double>& g, double& E) {
  using MemSpace = peclet::core::MemSpace;
  using RCell = ConvexCell<Real, kPoreMaxPlanes, kPoreMaxTriangles>;
  const Real Larr[3] = {L[0], L[1], L[2]};
  Kokkos::View<Real*, MemSpace> dw;
  Kokkos::View<long*, MemSpace> gd;
  {
    Kokkos::View<Real*, MemSpace> dpos("if.pos", 3 * N);
    Kokkos::deep_copy(dpos, Kokkos::View<const Real*, Kokkos::HostSpace>(x.data(), 3 * N));
    auto res = buildTessellation<Real, false, Sdf>(dpos, dw, N, Larr, sw, N, gd, sdf, true);
    auto off = detail::toHostVecT<int>(res.view.cellFacetOffset);
    auto cnt = detail::toHostVecT<int>(res.view.cellFacetCount);
    auto nbr = detail::toHostVecT<peclet::voro::gid_t>(res.view.facetNeighbor);
    g.assign(3 * N, 0.0);
    E = 0;
    for (int c = 0; c < N; ++c) {
      RCell cell;
      reconstructCellFromNeighbours(cell, x, c, off, cnt, nbr, L, N);
      if (cell.empty() || cell.overflow)
        continue;

      // gather per-face area magnitudes Ag[k] and the area Jacobian dA[k][l][cc] = ∂A_k/∂n_l.
      const int np = cell.np;
      std::vector<double> Ag(np, 0.0), dA((size_t)np * np * 3, 0.0);
      gatherFaceAreaJacobian(cell, Ag, dA);
      // interfacial energy of this cell (½ per face — each interface face is shared by two cells),
      // and dGeom/dn_l accumulated over the cell's interface faces.
      std::vector<double> gn(3 * np, 0.0);
      for (int k = 0; k < np; ++k) {
        const int j = cell.pnbr[k];
        if (j < 0 || j >= N || type[j] == type[c])
          continue;  // only different-type faces
        E += 0.5 * sigma * Ag[k];
        for (int l = 0; l < np; ++l)
          for (int cc = 0; cc < 3; ++cc)
            gn[3 * l + cc] += 0.5 * sigma * dA[((size_t)k * np + l) * 3 + cc];
      }
      // route ∂E_c/∂n_l → positions (self + neighbours) and scatter into g.
      scatterPlaneGradient(cell, x, c, N, L, gn, g);
    }
  }
}
}  // namespace detail

/// Result of interfaceMinimize: the interfacial energy E = Σ σ A_ij at the returned positions and
/// its ratio to the starting energy (its own record — it is not a volume-error report, so it does
/// not reuse OtResult's fields).
struct InterfaceResult {
  int iters = 0;
  double energy = 0.0;       ///< final interfacial energy
  double energyRatio = 1.0;  ///< energy / initial energy
  bool converged = false;
};

template <class Real, class Sdf = NoSdf>
InterfaceResult interfaceMinimize(std::vector<Real>& pos, const std::vector<int>& type,
                                  double sigma, const Real L[3], int N, int sw, const Sdf& sdf,
                                  int maxIter, Real tol, bool verbose = false) {
  using MemSpace = peclet::core::MemSpace;
  const Real Larr[3] = {L[0], L[1], L[2]};
  Kokkos::View<Real*, MemSpace> dw;
  Kokkos::View<long*, MemSpace> gd;
  // Rung A3: the energy + gradient come from the PUBLISHED facet-edge area Jacobians
  // (buildTessellation with withAreaGrad) through energy::interfaceEnergyForce — one device
  // kernel over the view, no per-cell reconstruction (the old path is detail::
  // interfaceGradReconstruct, now the test oracle). Two-type tension table: σ off-diagonal.
  int nTypes = 1;
  for (int t : type)
    nTypes = std::max(nTypes, t + 1);
  Kokkos::View<int*, MemSpace> dtype("if.type", N);
  Kokkos::deep_copy(dtype, Kokkos::View<const int*, Kokkos::HostSpace>(type.data(), N));
  Kokkos::View<Real*, MemSpace> dten("if.tension", (size_t)nTypes * nTypes);
  {
    auto h = Kokkos::create_mirror_view(dten);
    for (int a = 0; a < nTypes; ++a)
      for (int b = 0; b < nTypes; ++b)
        h(a * nTypes + b) = (a == b) ? Real(0) : (Real)sigma;
    Kokkos::deep_copy(dten, h);
  }
  Kokkos::View<Real*, MemSpace> dpos("if.pos", 3 * N), dforce("if.force", 3 * N);
  auto energyGrad = [&](const std::vector<Real>& x, std::vector<double>& g, double& E) {
    Kokkos::deep_copy(dpos, Kokkos::View<const Real*, Kokkos::HostSpace>(x.data(), 3 * N));
    auto res = buildTessellation<Real, false, Sdf>(dpos, dw, N, Larr, sw, N, gd, sdf, true, -1, {},
                                                   {}, {}, {}, {}, {}, 0, nullptr, {},
                                                   /*withAreaGrad=*/true);
    Kokkos::deep_copy(dforce, Real(0));
    E = (double)energy::interfaceEnergyForce<Real, Voronoi, Sdf>(res.view, dtype, dten, nTypes,
                                                                 dpos, dw, L[0], dforce, {}, sdf);
    auto gh = detail::toHostVec<Real>(dforce);
    g.assign(gh.begin(), gh.end());
  };

  InterfaceResult R;
  std::vector<double> g;
  double E;
  energyGrad(pos, g, E);
  const double E0 = E;
  if (verbose) {  // FD-validate the interfacial-area gradient (one DOF)
    const int d = 3 * (N / 2);
    const double h = 1e-7;
    std::vector<Real> xp = pos;
    std::vector<double> gp, gm;
    double Ep, Em;
    xp[d] += (Real)h;
    energyGrad(xp, gp, Ep);
    xp[d] -= (Real)(2 * h);
    energyGrad(xp, gm, Em);
    std::printf("      FD dE/dx_%d: analytic=%.4e fd=%.4e\n", d, g[d], (Ep - Em) / (2 * h));
  }
  for (int it = 0; it < maxIter; ++it) {
    double gnorm = 0;
    for (double v : g)
      gnorm = std::max(gnorm, std::fabs(v));
    R.iters = it;
    R.energy = E;
    if (verbose)
      std::printf("  [iface] iter %2d  E=%.6e gnorm=%.3e\n", it, E, gnorm);
    if (gnorm < tol) {
      R.converged = true;
      break;
    }
    // steepest descent with Armijo line search on E (dq = −g, g·dq = −|g|² < 0). Bound the initial
    // step to a trust region (≈2% of the spacing) so it does not overshoot across the non-smooth
    // topology-change kinks of the interfacial energy.
    const double gdq = -std::inner_product(g.begin(), g.end(), g.begin(), 0.0);
    const double spacing = std::cbrt((double)L[0] * L[1] * L[2] / N);
    double alpha = std::min(1.0, 0.02 * spacing / std::max(gnorm, 1e-30));
    bool accepted = false;
    std::vector<Real> xtry(3 * N);
    std::vector<double> gt;
    double Et;
    for (int bt = 0; bt < 30; ++bt) {
      for (int i = 0; i < 3 * N; ++i)
        xtry[i] = pos[i] - (Real)(alpha * g[i]);
      energyGrad(xtry, gt, Et);
      if (Et <= E + 1e-4 * alpha * gdq) {
        pos = xtry;
        g = gt;
        E = Et;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted)
      break;
  }
  R.energyRatio = E / std::max(E0, 1e-30);
  return R;
}

// ================================================================================================
// Device-resident volume optimiser (pure Voronoi positions) — every per-Newton computation runs on
// the Kokkos device: gradient assembly, matrix-free Gauss-Newton matvec, Jacobi-preconditioned CG,
// line search, and the DOF update. Only convergence scalars (energy, dot products) cross to host.
// This is the device path per docs/DEVICE_RESIDENCY_PLAN.md; the host meshVolumeOptimize is its
// oracle. (Weight DOFs, colored-GS-on-device, and MPI halo exchange are the recorded next
// increments.)
// ================================================================================================
template <class Real, class Sdf = NoSdf>
OtResult meshVolumeOptimizeDevice(std::vector<Real>& posHost, const std::vector<Real>& vsetIn,
                                  const Real L[3], int N, int sw, const Sdf& sdf, int maxNewton,
                                  Real tol, int cgIters = kOptimizerCgIters, bool verbose = false) {
  using MemSpace = peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  using DV = Kokkos::View<double*, MemSpace>;
  const Real Larr[3] = {L[0], L[1], L[2]};
  const double gamma = 1.0, boxVol = (double)L[0] * L[1] * L[2];
  const int nD = 3 * N;

  double sumVset = 0;
  for (int i = 0; i < N; ++i)
    sumVset += vsetIn[i];
  DV vset("mo.vset", N);
  {
    auto h = Kokkos::create_mirror_view(vset);
    for (int i = 0; i < N; ++i)
      h(i) = vsetIn[i] * (boxVol / sumVset);
    Kokkos::deep_copy(vset, h);
  }
  Kokkos::View<Real*, MemSpace> dpos("mo.pos", 3 * N), dw;
  Kokkos::deep_copy(dpos, Kokkos::View<const Real*, Kokkos::HostSpace>(posHost.data(), 3 * N));
  Kokkos::View<long*, MemSpace> gd;

  constexpr bool kHasSdfD = !std::is_same_v<Sdf, peclet::voro::NoSdf>;
  DV g("mo.g", nD), dq("mo.dq", nD), diag("mo.diag", nD);
  DV rr("mo.r", nD), z("mo.z", nD), pp("mo.p", nD), Ap("mo.Ap", nD), yy("mo.y", N);
  DV wallG("mo.wallG", nD);  // per-cell SDF wall-facet own-seed term (zero without an SDF)

  // Score a built tessellation: E + max/mean vol error + empty count (device reduce).
  auto score = [&](TessellatorResult<Real>& res, double& E, double& maxErr, double& meanErr,
                   long& nBad) {
    auto vol = res.view.cellVolume;
    auto vs = vset;
    double e = 0, mx = 0, mn = 0;
    long nb = 0;
    Kokkos::parallel_reduce(
        "mo.E", Kokkos::RangePolicy<Exec>(0, N),
        KOKKOS_LAMBDA(int i, double& le, double& lmx, double& lmn, long& lnb) {
          const double d = vol(i) - vs(i);
          le += gamma * d * d;
          lmx = Kokkos::max(lmx, Kokkos::fabs(d));
          lmn += Kokkos::fabs(d);
          if (vol(i) <= 0.0)
            ++lnb;
        },
        e, Kokkos::Max<double>(mx), mn, nb);
    E = e;
    maxErr = mx;
    meanErr = mn / N;
    nBad = nb;
  };
  // Build the tessellation at `x` and score it.
  auto evaluate = [&](const Kokkos::View<Real*, MemSpace>& x, TessellatorResult<Real>& res,
                      double& E, double& maxErr, double& meanErr, long& nBad) {
    res = buildTessellation<Real, false, Sdf>(x, dw, N, Larr, sw, N, gd, sdf, true);
    score(res, E, maxErr, meanErr, nBad);
  };

  TessellatorResult<Real> res;
  double E, maxErr, meanErr;
  long nBad;
  evaluate(dpos, res, E, maxErr, meanErr, nBad);
  if constexpr (kHasSdfD) {
    // Renormalize the targets to the ACTUAL tessellated volume (the pore volume under the SDF
    // clip; == boxVol unclipped) — the host oracle rescales per build; the clip volume is fixed,
    // so once suffices. Then re-score with the renormalized targets (no rebuild).
    double totVol = 0;
    auto vol0 = res.view.cellVolume;
    Kokkos::parallel_reduce(
        "mo.totvol", Kokkos::RangePolicy<Exec>(0, N),
        KOKKOS_LAMBDA(int i, double& l) { l += vol0(i); }, totVol);
    const double sc = (totVol > 0) ? totVol / boxVol : 1.0;
    auto vsc = vset;
    Kokkos::parallel_for(
        "mo.vscale", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(int i) { vsc(i) *= sc; });
    score(res, E, maxErr, meanErr, nBad);
  }

  OtResult R;
  for (int it = 0; it < maxNewton; ++it) {
    auto off = res.view.cellFacetOffset;
    auto cnt = res.view.cellFacetCount;
    auto nbr = res.view.facetNeighbor;
    auto dvr = res.view.facetConnect;  // ∂V_c/∂r per facet
    auto vol = res.view.cellVolume;
    auto vs = vset;

    // SDF wall-facet own-seed term (device mirror of the host stencil's wall block): sum the
    // published wall-facet outward area vectors gw = Σ_wall A_k, then chain through the seed-foot
    // wall model n(x) = −φ ∇φ/|∇φ|²: leading term −(û·gw)û (|∇φ|-independent) + the φ/|∇φ|
    // curvature term ∝ ∇²φ. Recomputed each Newton iteration from the CURRENT tessellation.
    if constexpr (kHasSdfD) {
      auto area = res.view.facetArea;
      auto wG = wallG;
      auto X = dpos;
      auto sdfD = sdf;
      Kokkos::parallel_for(
          "mo.wall", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(int c) {
            double gw0 = 0, gw1 = 0, gw2 = 0;
            for (int f = off(c); f < off(c) + cnt(c); ++f)
              if ((int)nbr(f) == kBoundaryFacet) {
                gw0 += area(3 * f);
                gw1 += area(3 * f + 1);
                gw2 += area(3 * f + 2);
              }
            // Rung A3: the shared seed-foot chain (sdf.hpp::sdfWallChain), same arithmetic.
            const double gwd[3] = {gw0, gw1, gw2};
            double fw[3] = {0.0, 0.0, 0.0};
            sdfWallChain<Real>(sdfD, X(3 * c), X(3 * c + 1), X(3 * c + 2), gwd, fw);
            const double wx = fw[0], wy = fw[1], wz = fw[2];
            wG(3 * c) = wx;
            wG(3 * c + 1) = wy;
            wG(3 * c + 2) = wz;
          });
    }

    // gradient g and Gauss-Newton diagonal (device, atomic scatter).
    Kokkos::deep_copy(g, 0.0);
    Kokkos::deep_copy(diag, 0.0);
    auto wGc = wallG;
    Kokkos::parallel_for(
        "mo.grad", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(int c) {
          const double Rc = 2.0 * gamma * (vol(c) - vs(c));
          double sx = wGc(3 * c), sy = wGc(3 * c + 1), sz = wGc(3 * c + 2);
          for (int f = off(c); f < off(c) + cnt(c); ++f) {
            const int j = (int)nbr(f);
            if (j < 0 || j >= N)
              continue;
            const double dx = dvr(3 * f), dy = dvr(3 * f + 1), dz = dvr(3 * f + 2);
            Kokkos::atomic_add(&g(3 * j), Rc * dx);
            Kokkos::atomic_add(&g(3 * j + 1), Rc * dy);
            Kokkos::atomic_add(&g(3 * j + 2), Rc * dz);
            Kokkos::atomic_add(&diag(3 * j), 2.0 * gamma * dx * dx);
            Kokkos::atomic_add(&diag(3 * j + 1), 2.0 * gamma * dy * dy);
            Kokkos::atomic_add(&diag(3 * j + 2), 2.0 * gamma * dz * dz);
            sx -= dx;
            sy -= dy;
            sz -= dz;
          }
          Kokkos::atomic_add(&g(3 * c), Rc * sx);
          Kokkos::atomic_add(&g(3 * c + 1), Rc * sy);
          Kokkos::atomic_add(&g(3 * c + 2), Rc * sz);
          Kokkos::atomic_add(&diag(3 * c), 2.0 * gamma * sx * sx);
          Kokkos::atomic_add(&diag(3 * c + 1), 2.0 * gamma * sy * sy);
          Kokkos::atomic_add(&diag(3 * c + 2), 2.0 * gamma * sz * sz);
        });
    double gnorm = 0;
    Kokkos::parallel_reduce(
        "mo.gnorm", Kokkos::RangePolicy<Exec>(0, nD),
        KOKKOS_LAMBDA(int i, double& m) { m = Kokkos::max(m, Kokkos::fabs(g(i))); },
        Kokkos::Max<double>(gnorm));

    R.iters = it;
    R.maxVolErr = maxErr;
    R.meanVolErr = meanErr;
    R.nEmpty = nBad;
    if (verbose)
      std::printf("  [dvmesh] iter %2d  E=%.4e maxVolErr=%.3e gnorm=%.3e nBad=%ld\n", it, E, maxErr,
                  gnorm, nBad);
    if (gnorm < tol) {
      R.converged = true;
      break;
    }

    // matrix-free Gauss-Newton apply H v = 2γ Jᵀ(J v) (two device passes: J into yy, Jᵀ scatter).
    auto Hmul = [&](const DV& v, DV& out) {
      auto y = yy;
      auto wGv = wallG;
      Kokkos::parallel_for(
          "mo.Jv", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(int c) {
            double yc = 0;
            for (int f = off(c); f < off(c) + cnt(c); ++f) {
              const int j = (int)nbr(f);
              if (j < 0 || j >= N)
                continue;
              for (int d = 0; d < 3; ++d)
                yc += dvr(3 * f + d) * (v(3 * j + d) - v(3 * c + d));
            }
            for (int d = 0; d < 3; ++d)
              yc += wGv(3 * c + d) * v(3 * c + d);  // wall own-seed term
            y(c) = yc;
          });
      Kokkos::deep_copy(out, 0.0);
      Kokkos::parallel_for(
          "mo.JTy", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(int c) {
            const double s = 2.0 * gamma * y(c);
            for (int f = off(c); f < off(c) + cnt(c); ++f) {
              const int j = (int)nbr(f);
              if (j < 0 || j >= N)
                continue;
              for (int d = 0; d < 3; ++d) {
                Kokkos::atomic_add(&out(3 * j + d), s * dvr(3 * f + d));
                Kokkos::atomic_add(&out(3 * c + d), -s * dvr(3 * f + d));
              }
            }
            for (int d = 0; d < 3; ++d)  // wall own-seed term
              Kokkos::atomic_add(&out(3 * c + d), s * wGv(3 * c + d));
          });
    };
    auto dot = [&](const DV& a, const DV& b) {
      double s = 0;
      Kokkos::parallel_reduce(
          "mo.dot", Kokkos::RangePolicy<Exec>(0, nD),
          KOKKOS_LAMBDA(int i, double& l) { l += a(i) * b(i); }, s);
      return s;
    };

    // Jacobi-preconditioned CG for H dq = −g (device).
    Kokkos::deep_copy(dq, 0.0);
    {
      auto G = g, D = diag;
      Kokkos::parallel_for(
          "mo.r0", Kokkos::RangePolicy<Exec>(0, nD), KOKKOS_LAMBDA(int i) {
            rr(i) = -G(i);
            z(i) = Kokkos::fabs(D(i)) > 1e-30 ? rr(i) / D(i) : rr(i);
            pp(i) = z(i);
          });
    }
    double rz = dot(rr, z), rz0 = rz;
    for (int k = 0; k < cgIters && rz > 1e-18 * rz0; ++k) {
      Hmul(pp, Ap);
      const double pAp = dot(pp, Ap);
      if (pAp <= 0)
        break;
      const double a = rz / pAp;
      {
        auto D = diag;
        Kokkos::parallel_for(
            "mo.cgupd", Kokkos::RangePolicy<Exec>(0, nD), KOKKOS_LAMBDA(int i) {
              dq(i) += a * pp(i);
              rr(i) -= a * Ap(i);
              z(i) = Kokkos::fabs(D(i)) > 1e-30 ? rr(i) / D(i) : rr(i);
            });
      }
      const double rzn = dot(rr, z);
      const double beta = rzn / rz;
      Kokkos::parallel_for(
          "mo.pupd", Kokkos::RangePolicy<Exec>(0, nD),
          KOKKOS_LAMBDA(int i) { pp(i) = z(i) + beta * pp(i); });
      rz = rzn;
    }
    const double gdq = dot(g, dq);

    // Armijo line search on E: x_try = x + α dir (device), rebuild + reduce E; backtrack. If the
    // Gauss-Newton step is rejected (its quadratic model degrades near dead/clipped cells), retry
    // along steepest descent −g before giving up — same globalization the host oracle uses.
    Kokkos::View<Real*, MemSpace> xtry("mo.xtry", 3 * N);
    auto lineSearch = [&](const DV& dir, double gdir) {
      double alpha = 1.0;
      for (int bt = 0; bt < 24; ++bt) {
        const double al = alpha;
        auto X = dpos, DQ = dir, XT = xtry;
        Kokkos::parallel_for(
            "mo.trial", Kokkos::RangePolicy<Exec>(0, nD),
            KOKKOS_LAMBDA(int i) { XT(i) = X(i) + (Real)(al * DQ(i)); });
        TessellatorResult<Real> resT;
        double Et, mxT, mnT;
        long nbT;
        evaluate(xtry, resT, Et, mxT, mnT, nbT);
        const bool feasible = kHasSdfD ? std::isfinite(Et) : (nbT == 0);
        if (feasible && Et <= E + 1e-4 * alpha * gdir) {
          Kokkos::deep_copy(dpos, xtry);
          res = resT;
          E = Et;
          maxErr = mxT;
          meanErr = mnT;
          nBad = nbT;
          return true;
        }
        alpha *= 0.5;
      }
      return false;
    };
    bool accepted = lineSearch(dq, gdq);
    if (!accepted) {
      // steepest-descent fallback: dq := −g (reuse dq as scratch), unit natural scale.
      auto G = g, DQ = dq;
      Kokkos::parallel_for(
          "mo.sd", Kokkos::RangePolicy<Exec>(0, nD), KOKKOS_LAMBDA(int i) { DQ(i) = -G(i); });
      accepted = lineSearch(dq, -dot(g, g));
    }
    if (!accepted)
      break;
  }
  // download the optimised positions.
  auto h = Kokkos::create_mirror_view(dpos);
  Kokkos::deep_copy(h, dpos);
  for (int i = 0; i < 3 * N; ++i)
    posHost[i] = h(i);
  return R;
}

}  // namespace peclet::voro

#endif  // PECLET_VORO_MESH_OPTIMIZER_HPP
