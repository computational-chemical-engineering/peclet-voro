/**
 * @file device/convex_cell.hpp
 * \brief Compact "ConvexCell" Voronoi cell — the option-A prototype.
 *
 * The Voronoi cell is the intersection of half-spaces {x : pn_k·x <= pd_k} (one per
 * neighbour, plus the six bounding-box planes). Instead of the half-edge ScratchCell's
 * ~21 KB of explicit topology, the cell is stored in the **dual**: each primal vertex
 * is the intersection of three planes, kept as a *triple of plane indices* (one byte
 * each). The whole cell is then a small triangle list (~a few hundred bytes) that lives
 * in registers / a tiny local frame — the point of the prototype is that this lifts GPU
 * occupancy far above the 32 KB-frame half-edge path (which is occupancy-bound at ~29%).
 *
 * Clipping by a new plane p (GEOGRAM / Ray-et-al. convex-cell clip): mark the triangles
 * whose dual vertex falls outside p (cut away), find the horizon (edges shared between a
 * cut and a kept triangle), and add a new triangle (x,y,p) per horizon edge — p becomes a
 * new face. No stored adjacency: the triangle sharing an edge {x,y} is found by a small
 * scan (the cell is tiny). Cuts are applied closest-first with the same security radius
 * early-out as the half-edge path.
 *
 * This is a DIFFERENT algorithm from the legacy half-edge cutter, so it is NOT bit-exact
 * with that oracle; it is validated to ~1e-9 against voro++ and the space-filling identity
 * (Σ cell volumes == box volume). Core header: Kokkos only.
 */
#ifndef PECLET_VORO_CONVEX_CELL_HPP
#define PECLET_VORO_CONVEX_CELL_HPP

#include <Kokkos_Core.hpp>

#include "peclet/voro/params.hpp"        // kMaxPlanes / kMaxTriangles: the capacity defaults
#include "peclet/voro/plane_policy.hpp"  // Voronoi/Power plane-from-DOF policies (leaf: Kokkos only)

// Loop unroll hint, applied ONLY in the CUDA/HIP device passes (where it lets the compiler
// scalarize small dynamically-indexed local arrays into registers); a no-op on the host so gcc sees
// no unknown pragma.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define VOR_UNROLL _Pragma("unroll")
#else
#define VOR_UNROLL
#endif

namespace peclet::voro {

namespace detail {
// Minimal forward-mode dual number (value + K partials) used by ConvexCell::geomVolumeAreaGrad (the
// geomFull area-Jacobian). Templated on Real so it routes through nvcc/hipcc like the rest of the
// header.
template <class Real, int K>
struct Dual {
  Real v;
  Real d[K];
};
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> dnum(Real c) {
  Dual<Real, K> r;
  r.v = c;
  for (int i = 0; i < K; ++i)
    r.d[i] = Real(0);
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> dseed(Real c, int s) {
  Dual<Real, K> r = dnum<Real, K>(c);
  r.d[s] = Real(1);
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> operator+(const Dual<Real, K>& a, const Dual<Real, K>& b) {
  Dual<Real, K> r;
  r.v = a.v + b.v;
  for (int i = 0; i < K; ++i)
    r.d[i] = a.d[i] + b.d[i];
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> operator-(const Dual<Real, K>& a, const Dual<Real, K>& b) {
  Dual<Real, K> r;
  r.v = a.v - b.v;
  for (int i = 0; i < K; ++i)
    r.d[i] = a.d[i] - b.d[i];
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> operator*(const Dual<Real, K>& a, const Dual<Real, K>& b) {
  Dual<Real, K> r;
  r.v = a.v * b.v;
  for (int i = 0; i < K; ++i)
    r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> operator/(const Dual<Real, K>& a, const Dual<Real, K>& b) {
  Dual<Real, K> r;
  const Real inv = Real(1) / b.v;
  r.v = a.v * inv;
  for (int i = 0; i < K; ++i)
    r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> dsqrt(const Dual<Real, K>& a) {
  Dual<Real, K> r;
  r.v = Kokkos::sqrt(a.v);
  const Real inv = (r.v > Real(0)) ? Real(1) / (Real(2) * r.v) : Real(0);
  for (int i = 0; i < K; ++i)
    r.d[i] = a.d[i] * inv;
  return r;
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> ddot(const Dual<Real, K> a[3], const Dual<Real, K> b[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION void dcross(const Dual<Real, K> a[3], const Dual<Real, K> b[3],
                                   Dual<Real, K> o[3]) {
  o[0] = a[1] * b[2] - a[2] * b[1];
  o[1] = a[2] * b[0] - a[0] * b[2];
  o[2] = a[0] * b[1] - a[1] * b[0];
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION Dual<Real, K> ddet3(const Dual<Real, K> a[3], const Dual<Real, K> b[3],
                                           const Dual<Real, K> c[3]) {
  Dual<Real, K> bc[3];
  dcross(b, c, bc);
  return ddot(a, bc);
}
template <class Real, int K>
KOKKOS_INLINE_FUNCTION void dedgeFoot(const Dual<Real, K> v[3], const Dual<Real, K> c[3],
                                      Dual<Real, K> f[3]) {
  const Dual<Real, K> s = ddot(v, c) / ddot(c, c);
  f[0] = v[0] - s * c[0];
  f[1] = v[1] - s * c[1];
  f[2] = v[2] - s * c[2];
}
}  // namespace detail

/// Compact convex Voronoi cell. MAXP planes (<=255 so a plane index fits in a byte),
/// MAXT dual triangles (= primal vertices). Trivially default-constructible (POD) so it
/// lives in registers / a per-thread stack.
template <class Real, int MAXP = kMaxPlanes, int MAXT = kMaxTriangles, bool TrackAdj = false>
struct ConvexCell {
  static_assert(MAXP <= 255, "plane index must fit in unsigned char");
  static constexpr int kMaxP = MAXP;  ///< plane capacity (consumers size scratch by these)
  static constexpr int kMaxT = MAXT;  ///< dual-triangle (vertex) capacity
  static constexpr bool kTrackAdj =
      TrackAdj;  ///< lets templated consumers (store save/load) branch at compile time
  /// Plane k is the half-space {x : n_k·x <= nn_k}. `n_k` is its OUTWARD normal with |n_k| = the
  /// seed->plane distance, and |nn_k| = n_k·n_k. sign(nn_k) = σ_k is +1 iff the seed (origin) is
  /// strictly inside the half-space: a power seed may lie outside its own cell (radical offset
  /// d < 0), where nn_k = −|n_k|². The foot of the perpendicular from the seed is q_k = σ_k n_k
  /// (footPoint). Box, SDF-wall and Voronoi planes always have σ = +1 (q = n; Voronoi r = 2n).
  /// Written only by setHalfSpace (neighbour planes) and initBox/initBoxPlanes/WallStore (σ = +1).
  Real n[MAXP][3];
  Real nn[MAXP];   ///< signed offset σ·|n|²: the half-space test is n·x <= nn
  int pnbr[MAXP];  ///< neighbour seed id per plane (<0 => bounding box)
  int np;          ///< number of planes
  unsigned char t0[MAXT], t1[MAXT], t2[MAXT];  ///< triangle = triple of plane indices
  Real vx[MAXT], vy[MAXT], vz[MAXT];           ///< cached dual-vertex position per triangle
  bool alive[MAXT];                            ///< triangle live flag
  int nt;                                      ///< triangle high-water mark
  bool overflow;    ///< set if MAXP/MAXT exceeded -> cell invalid, caller falls back
  bool degenerate;  ///< a cut overrode a round-off sign by the topology rule (inconsistentFan,
                    ///< growDisk): the cell is valid and exact up to round-off, but its input
                    ///< was (near-)cospherical. Informational; reported as kDegenerate.

  /// Per-triangle edge adjacency, maintained incrementally in `clip` when TrackAdj — the input to
  /// the O(nt) Lawson local-convexity certificate (`isLocallyConvex`). Zero-footprint when
  /// !TrackAdj
  /// (`Kokkos::Array<int,0>` is the intended empty case, so `sizeof(ConvexCell<...,false>)` is
  /// unchanged).
  ///   adj[t*3 + e] = index of the live triangle sharing edge-slot e of triangle t.
  /// Edge-slot convention (must match findSharing / fan enumeration):
  ///   slot 0 = edge {vtx0, vtx1}, slot 1 = edge {vtx1, vtx2}, slot 2 = edge {vtx2, vtx0},
  /// where (vtx0,vtx1,vtx2) = (t0[t], t1[t], t2[t]).
  /// The cell surface is a closed triangulation (topological sphere), so every edge is shared by
  /// exactly two live triangles; adj entries for live triangles are never -1 in a valid state.
  /// Killed triangles keep stale adj (they are alive==false, so the oracle ignores them and clip
  /// never follows into them).
  Kokkos::Array<int, (TrackAdj ? MAXT : 0) * 3> adj;

  /// Seed the cell with the big cuboid of extent (L0,L1,L2) centred on the seed.
  /// Planes 0:+x 1:-x 2:+y 3:-y 4:+z 5:-z; the 8 corners are the dual triangles.
  KOKKOS_INLINE_FUNCTION void initBox(Real L0, Real L1, Real L2) {
    const Real h[3] = {Real(0.5) * L0, Real(0.5) * L1, Real(0.5) * L2};
    for (int ax = 0; ax < 3; ++ax) {
      for (int s = 0; s < 2; ++s) {
        const int k = 2 * ax + s;
        n[k][0] = n[k][1] = n[k][2] = 0;
        n[k][ax] = (s == 0) ? h[ax] : -h[ax];  // foot point = (±h) e_ax
        nn[k] = h[ax] * h[ax];
        pnbr[k] = -1;
      }
    }
    np = 6;
    nt = 0;
    overflow = false;
    degenerate = false;
    // 8 corners: x-plane (0|1), y-plane (2|3), z-plane (4|5)
    for (int sx = 0; sx < 2; ++sx)
      for (int sy = 0; sy < 2; ++sy)
        for (int sz = 0; sz < 2; ++sz) {
          t0[nt] = (unsigned char)(0 + sx);
          t1[nt] = (unsigned char)(2 + sy);
          t2[nt] = (unsigned char)(4 + sz);
          alive[nt] = true;
          computeVertex(nt);
          ++nt;
        }
    if constexpr (TrackAdj)
      rebuildAdjacency();  // one-time bootstrap (~12 box triangles)
  }

  /// Store plane k as the half-space {x : p·x <= d} for either sign of d (design note
  /// DESIGN_NOTE_OUTSIDE_SEED §5.1): n = (|d|/|p|²)·p (outward), nn = sign(d)·|n|². d > 0 is the
  /// legacy foot-point arithmetic bit for bit; d < 0 is its exact negation. A computed d of exactly
  /// 0 (seed on its own facet plane, Power only) is evaluated as d = ε|p|², one unit of the
  /// round-off d carries. Coincident seeds (p = 0) keep the legacy zero plane.
  KOKKOS_INLINE_FUNCTION void setHalfSpace(int k, const Real p[3], Real d) {
    const Real l2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    if (!(l2 > Real(0))) {
      const Real a = Real(0);
      n[k][0] = a * p[0];
      n[k][1] = a * p[1];
      n[k][2] = a * p[2];
      nn[k] = n[k][0] * n[k][0] + n[k][1] * n[k][1] + n[k][2] * n[k][2];
      return;
    }
    if (d == Real(0))
      d = Kokkos::Experimental::epsilon_v<Real> * l2;
    if (d > Real(0)) {
      const Real a = d / l2;
      n[k][0] = a * p[0];
      n[k][1] = a * p[1];
      n[k][2] = a * p[2];
      nn[k] = n[k][0] * n[k][0] + n[k][1] * n[k][1] + n[k][2] * n[k][2];
    } else {  // the seed is outside this half-space
      const Real a = (-d) / l2;
      n[k][0] = a * p[0];
      n[k][1] = a * p[1];
      n[k][2] = a * p[2];
      nn[k] = -(n[k][0] * n[k][0] + n[k][1] * n[k][1] + n[k][2] * n[k][2]);
    }
  }
  /// Foot of the perpendicular from the seed onto plane k: q_k = σ_k n_k (exact negation).
  KOKKOS_INLINE_FUNCTION void footPoint(int k, Real out[3]) const {
    if (nn[k] < Real(0)) {
      out[0] = -n[k][0];
      out[1] = -n[k][1];
      out[2] = -n[k][2];
    } else {
      out[0] = n[k][0];
      out[1] = n[k][1];
      out[2] = n[k][2];
    }
  }
  /// σ_k = sign(nn_k) as ±1 (+1 for nn_k = 0).
  KOKKOS_INLINE_FUNCTION Real sigmaOf(int k) const { return nn[k] < Real(0) ? Real(-1) : Real(1); }
  /// Seed->plane distance |n_k|.
  KOKKOS_INLINE_FUNCTION Real planeDistance(int k) const {
    return Kokkos::sqrt(Kokkos::fabs(nn[k]));
  }
  /// Signed support h_k: the seed's signed distance to plane k, positive inside.
  KOKKOS_INLINE_FUNCTION Real signedSupport(int k) const {
    return nn[k] >= Real(0) ? Kokkos::sqrt(nn[k]) : -Kokkos::sqrt(-nn[k]);
  }

  /// True iff some live triangle references a plane with nn < 0 (the seed lies outside that
  /// half-space, hence outside its own cell). Always false for Voronoi cells.
  KOKKOS_INLINE_FUNCTION bool anyLiveNegOffset() const {
    bool anyNeg = false;  // O(np) pre-check: no negative plane at all is the common case
    for (int k = 0; k < np; ++k)
      anyNeg = anyNeg || nn[k] < Real(0);
    if (!anyNeg)
      return false;
    for (int t = 0; t < nt; ++t)
      if (alive[t] && (nn[t0[t]] < Real(0) || nn[t1[t]] < Real(0) || nn[t2[t]] < Real(0)))
        return true;
    return false;
  }

  /// Compute and cache the dual vertex of triangle t (where its three planes meet,
  /// Cramer's rule). Called once when a triangle is created; all later reads use the
  /// cache (vx/vy/vz), so the per-cell vertex solves are O(#triangles), not O(#clips ·
  /// #triangles) — the difference between compute-bound and not.
  KOKKOS_INLINE_FUNCTION void computeVertex(int t) {
    const Real* a = n[t0[t]];
    const Real* b = n[t1[t]];
    const Real* c = n[t2[t]];
    const Real da = nn[t0[t]], db = nn[t1[t]], dc = nn[t2[t]];
    const Real bc[3] = {b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2],
                        b[0] * c[1] - b[1] * c[0]};
    const Real ca[3] = {c[1] * a[2] - c[2] * a[1], c[2] * a[0] - c[0] * a[2],
                        c[0] * a[1] - c[1] * a[0]};
    const Real ab[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0]};
    const Real det = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
    const Real inv = det != Real(0) ? Real(1) / det : Real(0);
    vx[t] = (da * bc[0] + db * ca[0] + dc * ab[0]) * inv;
    vy[t] = (da * bc[1] + db * ca[1] + dc * ab[1]) * inv;
    vz[t] = (da * bc[2] + db * ca[2] + dc * ab[2]) * inv;
  }

  /// Set ONLY the six bounding-box planes (0:+x 1:-x 2:+y 3:-y 4:+z 5:-z), np=6, no triangles.
  /// Used to rebuild a cell from a compact stored topology: the caller then overwrites np/nt and
  /// the triangle structure and calls reevalGeometry() (which fills the neighbour planes + all
  /// vertices).
  KOKKOS_INLINE_FUNCTION void initBoxPlanes(Real L0, Real L1, Real L2) {
    const Real h[3] = {Real(0.5) * L0, Real(0.5) * L1, Real(0.5) * L2};
    for (int ax = 0; ax < 3; ++ax)
      for (int s = 0; s < 2; ++s) {
        const int k = 2 * ax + s;
        n[k][0] = n[k][1] = n[k][2] = 0;
        n[k][ax] = (s == 0) ? h[ax] : -h[ax];  // foot point = (±h) e_ax
        nn[k] = h[ax] * h[ax];
        pnbr[k] = -1;
      }
    np = 6;
    overflow = false;
    degenerate = false;
  }

  /// Part II (moving points): re-evaluate this cell's geometry IN PLACE after the seeds moved,
  /// REUSING the resident topology (the surviving plane set `pnbr` + the dual-triangle structure
  /// t0/t1/t2/alive). No gather, no clip: each neighbour plane is rebuilt from the neighbour's new
  /// position (box planes pnbr<0 are fixed), then every live vertex is recomputed. Correct exactly
  /// when the topology is unchanged (the common case for small per-step displacement); a topology
  /// flip must be detected + repaired separately (Phase 1.5). `pos` is the global seed array (x-
  /// fastest, 3*N); `Lx, Ly, Lz` the periodic box lengths for min-imaging.
  ///
  /// Policy = Voronoi (default) rebuilds the bisector foot point n = ½r (byte-identical to the
  /// historical path). Policy = Power rebuilds the radical plane {x : r·x <= d},
  /// d = ½(|r|²+w_self−w_nbr), through setHalfSpace (either sign of d: a plane whose d changes
  /// sign between steps changes representation continuously); pass the cell's own weight `wSelf`
  /// and the global `weight` array (indexed by pnbr[k]). `weight` may be null for Voronoi.
  template <class Policy = Voronoi>
  KOKKOS_INLINE_FUNCTION void reevalGeometry(Real sx, Real sy, Real sz, const Real* pos, Real Lx,
                                             Real Ly, Real Lz, Real wSelf = Real(0),
                                             const Real* weight = nullptr) {
    const Real Lxh = Real(0.5) * Lx, Lyh = Real(0.5) * Ly, Lzh = Real(0.5) * Lz;
    for (int k = 0; k < np; ++k) {
      if (pnbr[k] < 0)
        continue;  // bounding-box / SDF-wall plane — does not move
      const int g = pnbr[k];
      Real rx = pos[3 * g] - sx, ry = pos[3 * g + 1] - sy, rz = pos[3 * g + 2] - sz;
      rx = rx > Lxh ? rx - Lx : (rx < -Lxh ? rx + Lx : rx);
      ry = ry > Lyh ? ry - Ly : (ry < -Lyh ? ry + Ly : ry);
      rz = rz > Lzh ? rz - Lz : (rz < -Lzh ? rz + Lz : rz);
      if constexpr (Policy::kHasWeightDof) {
        // radical plane {x : r·x <= d}, d = ½(|r|² + w_self − w_nbr). d > 0 (the seed inside):
        // the legacy foot-point expressions verbatim, so nvcc contracts them as before (G6 on
        // CUDA); setHalfSpace's d > 0 branch is the same arithmetic. d <= 0: sign-safe overwrite.
        const Real r[3] = {rx, ry, rz};
        const Real rho = rx * rx + ry * ry + rz * rz;
        const Real off = Policy::template offsetFromRel<Real>(r, wSelf, weight[g]);
        const Real a = rho > Real(0) ? off / rho : Real(0);
        n[k][0] = a * rx;
        n[k][1] = a * ry;
        n[k][2] = a * rz;
        nn[k] = n[k][0] * n[k][0] + n[k][1] * n[k][1] + n[k][2] * n[k][2];
        if (!(off > Real(0)))
          setHalfSpace(k, r, off);
      } else {
        // foot point of the Voronoi bisector: n = ½r, offset nn = |n|² = ¼|r|²
        const Real hx = Real(0.5) * rx, hy = Real(0.5) * ry, hz = Real(0.5) * rz;
        n[k][0] = hx;
        n[k][1] = hy;
        n[k][2] = hz;
        nn[k] = hx * hx + hy * hy + hz * hz;
      }
    }
    for (int t = 0; t < nt; ++t)
      if (alive[t])
        computeVertex(t);
  }

  /// Part II detection (D2 — the "convexity"/self-consistency certificate). After a re-eval on the
  /// FIXED stored topology, the cell is the intersection of its half-spaces ONLY if every dual
  /// vertex still lies inside every OTHER plane of the cell: n_k·v ≤ nn_k. If some vertex pokes out
  /// past a plane k (by more than `tol`, an absolute distance), that plane should have cut it ⇒ the
  /// stored topology is stale (a face was lost / an internal flip happened) ⇒ this cell needs a
  /// topology rebuild. This is purely cell-local (no neighbour data): it catches LOST faces
  /// directly. A GAINED face (an external seed that has moved close enough to cut this cell) is NOT
  /// visible here — the conjecture (to be tested empirically) is that such an event makes the
  /// PARTNER cell self-inconsistent, so a global sweep of this test still flags it. Exception: an
  /// SDF/boundary plane has no partner cell, so boundary cells need a separate boundary watch.
  KOKKOS_INLINE_FUNCTION bool isSelfConsistent(Real tol) const {
    // Branch-free max-slack accumulation (no per-thread early-out divergence): the whole-cell worst
    // perpendicular poke is compared to `tol` once at the end. The brute scan is the complete
    // certificate — it catches far-pokes by NON-adjacent planes too, which the local (Lawson) form
    // deliberately does not. (An early-out variant would only help when np is large AND fail-fast
    // rate is high; measure first.)
    Real maxd = Real(0);
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real v[3] = {vx[t], vy[t], vz[t]};
      for (int k = 0; k < np; ++k) {
        if (t0[t] == k || t1[t] == k || t2[t] == k)
          continue;  // a plane that defines this vertex
        const Real s = n[k][0] * v[0] + n[k][1] * v[1] + n[k][2] * v[2] - nn[k];
        if (s >
            Real(0)) {  // v outside plane k; convert to a perpendicular distance for the tol test
          const Real invlen =
              (nn[k] != Real(0)) ? Real(1) / Kokkos::sqrt(Kokkos::fabs(nn[k])) : Real(0);
          maxd = Kokkos::max(maxd, s * invlen);
        }
      }
    }
    return maxd <= tol;
  }

  /// Part-II repair signal (Phase 1): the convexity/in-sphere certificate above, additionally
  /// emitting the **violated-plane partner seed(s)** — the `pnbr` id of each stored plane k a
  /// re-evaluated vertex pokes past. By the §1 analysis (dynamic_update_decision_and_plan.md) these
  /// partners are exactly the *gaining* cells of a 2→3 flip (cells i,m that never flag themselves),
  /// so they are the cheap, local, connectivity-free signal that reaches them — necessary for a
  /// complete one-pass repair. Partners are deduplicated into outPartners[0..nPartners) (capped at
  /// maxPartners; the rare overflow just truncates — the periodic oracle is the backstop). A
  /// violated plane with pnbr<0 (box/SDF wall) has no partner cell: it still marks the cell
  /// inconsistent (so the cell itself is rebuilt) but emits no partner — the SDF boundary-contact
  /// trigger (Risk 1d) is the deferred complement that catches *gained* wall faces. Returns true
  /// iff the cell is self-consistent (no violation past `tol`).
  ///
  /// WEIGHTED/POWER: for a power cell the slack test `n_k·v ≤ nn_k` on the radical planes is the
  /// empty-orthosphere test (π_i(v) ≤ π_k(v)) wherever the seed is (inside or outside its cell).
  KOKKOS_INLINE_FUNCTION bool isSelfConsistentPartners(Real tol, int* outPartners, int maxPartners,
                                                       int& nPartners) const {
    nPartners = 0;
    bool consistent = true;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real v[3] = {vx[t], vy[t], vz[t]};
      for (int k = 0; k < np; ++k) {
        if (t0[t] == k || t1[t] == k || t2[t] == k)
          continue;  // a plane that defines this vertex
        const Real s = n[k][0] * v[0] + n[k][1] * v[1] + n[k][2] * v[2] - nn[k];
        if (s > Real(0)) {  // v outside plane k; perpendicular distance vs tol
          const Real invlen =
              (nn[k] != Real(0)) ? Real(1) / Kokkos::sqrt(Kokkos::fabs(nn[k])) : Real(0);
          if (s * invlen > tol) {
            consistent = false;
            const int part = pnbr[k];
            if (part >= 0) {  // box/SDF planes (pnbr<0) have no partner cell
              bool seen = false;
              for (int q = 0; q < nPartners; ++q)
                if (outPartners[q] == part) {
                  seen = true;
                  break;
                }
              if (!seen && nPartners < maxPartners)
                outPartners[nPartners++] = part;
            }
          }
        }
      }
    }
    return consistent;
  }

  /// Edge-opposite plane of the triangle `s` across shared edge {x,y}: the one vertex (plane index)
  /// of `s` that is neither x nor y. Helper for the Lawson local certificate.
  KOKKOS_INLINE_FUNCTION int oppositePlane(int s, int x, int y) const {
    const int a = t0[s], b = t1[s], c = t2[s];
    return (a != x && a != y) ? a : (b != x && b != y) ? b : c;
  }

  /// Compute the packed per-triangle "poke4" plane set the local certificate reads: for each live
  /// triangle, out[t*4 + 0..2] = the three edge-opposite planes (from `adj`, no findSharing) and
  /// out[t*4 + 3] = the dual Delaunay tet's FOURTH face (the one not incident to the seed) — the
  /// non-defining, non-edge-opposite plane the vertex is nearest to from inside (smallest positive
  /// slack). 0xff = none. Including the fourth face makes the local cert match the brute flag set
  /// (complete, not a subset). Dead triangles get all-0xff. Requires `adj` populated + the cached
  /// vertices; call once after the cell is finalised (gather / rebuild) and persist `out` — the
  /// cert then reads it directly each re-eval step, with NO per-vertex adj derivation.
  KOKKOS_INLINE_FUNCTION void computePoke4(unsigned char* out) const {
    static_assert(TrackAdj, "computePoke4 requires TrackAdj");
    for (int t = 0; t < nt; ++t) {
      if (!alive[t]) {
        out[t * 4 + 0] = out[t * 4 + 1] = out[t * 4 + 2] = out[t * 4 + 3] = 0xff;
        continue;
      }
      const int vt[3] = {t0[t], t1[t], t2[t]};
      int eo[3];
      for (int e = 0; e < 3; ++e) {
        const int s = adj[t * 3 + e];
        eo[e] = (s >= 0 && s < nt && alive[s]) ? oppositePlane(s, vt[e], vt[(e + 1) % 3]) : 0xff;
        out[t * 4 + e] = (unsigned char)(eo[e] & 0xff);
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real best = Real(3.4e38);
      int g = 0xff;
      for (int k = 0; k < np; ++k) {
        if (k == vt[0] || k == vt[1] || k == vt[2])
          continue;  // defining plane
        if (k == eo[0] || k == eo[1] || k == eo[2])
          continue;  // already an edge-opposite
        const Real slack = nn[k] - (n[k][0] * v[0] + n[k][1] * v[1] + n[k][2] * v[2]);
        if (slack >= Real(0) && slack < best) {
          best = slack;
          g = k;
        }
      }
      out[t * 4 + 3] = (unsigned char)(g & 0xff);
    }
  }

  /// Local convexity certificate (Lawson), O(nt). Per dual vertex, test it against its four
  /// precomputed `poke4` planes (the three edge-opposite + the fourth-face plane): the cell is
  /// locally Voronoi iff no vertex pokes past any of them. With the fourth face included this
  /// matches the brute certificate's flag set (Delaunay's lemma over the full dual tet), so it is
  /// complete, not a subset. Reads the planes from `poke4` (no `adj`), so it runs on ANY cell — the
  /// cert path keeps a lean cell + this persisted table.
  KOKKOS_INLINE_FUNCTION bool isLocallyConvex(const unsigned char* poke4, Real tol) const {
    Real maxd = Real(0);
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real v[3] = {vx[t], vy[t], vz[t]};
      for (int j = 0; j < 4; ++j) {
        const int k = (int)poke4[t * 4 + j];
        if (k == 0xff)
          continue;
        const Real sl = n[k][0] * v[0] + n[k][1] * v[1] + n[k][2] * v[2] - nn[k];
        if (sl > Real(0)) {
          const Real invlen =
              (nn[k] != Real(0)) ? Real(1) / Kokkos::sqrt(Kokkos::fabs(nn[k])) : Real(0);
          maxd = Kokkos::max(maxd, sl * invlen);
        }
      }
    }
    return maxd <= tol;
  }

  /// Partner-emitting form of `isLocallyConvex` — same `poke4` test, additionally emitting the
  /// violated-plane partner seed(s) (the `pnbr` id of each plane a vertex pokes past), deduplicated
  /// into outPartners. These are the gaining cells of a flip (the §1 repair signal) so the gather
  /// repair seeds Pass 1 from them.
  KOKKOS_INLINE_FUNCTION bool isLocallyConvexPartners(const unsigned char* poke4, Real tol,
                                                      int* outPartners, int maxPartners,
                                                      int& nPartners) const {
    nPartners = 0;
    bool consistent = true;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real v[3] = {vx[t], vy[t], vz[t]};
      for (int j = 0; j < 4; ++j) {
        const int k = (int)poke4[t * 4 + j];
        if (k == 0xff)
          continue;
        const Real sl = n[k][0] * v[0] + n[k][1] * v[1] + n[k][2] * v[2] - nn[k];
        if (sl > Real(0)) {
          const Real invlen =
              (nn[k] != Real(0)) ? Real(1) / Kokkos::sqrt(Kokkos::fabs(nn[k])) : Real(0);
          if (sl * invlen > tol) {
            consistent = false;
            const int part = pnbr[k];
            if (part >= 0) {
              bool seen = false;
              for (int q = 0; q < nPartners; ++q)
                if (outPartners[q] == part) {
                  seen = true;
                  break;
                }
              if (!seen && nPartners < maxPartners)
                outPartners[nPartners++] = part;
            }
          }
        }
      }
    }
    return consistent;
  }

  /// ∫_face |s|² dA of face k about the seed's foot point q_k on its plane (s in-plane): the second
  /// moment the Lloyd energy needs (a pyramid's ∫|y|² dy = h (h² A + M2)/5). Fan from the foot
  /// over the CCW-ordered polygon with SIGNED triangle areas (the foot may lie outside the face);
  /// the orientation is the outward normal n_k.
  KOKKOS_INLINE_FUNCTION Real faceMoment2(int k) const {
    Real fx[MAXFV], fy[MAXFV], fz[MAXFV];
    const int m = faceOrdered(k, fx, fy, fz);
    if (m < 3)
      return Real(0);
    const Real nl = planeDistance(k);
    if (!(nl > Real(0)))
      return Real(0);
    const Real ux = n[k][0] / nl, uy = n[k][1] / nl, uz = n[k][2] / nl;
    Real q[3];
    footPoint(k, q);  // reference point in the facet plane
    const Real nx = q[0], ny = q[1], nz = q[2];
    Real M2 = Real(0);
    for (int q = 0; q < m; ++q) {
      const int r = (q + 1) % m;
      const Real a[3] = {fx[q] - nx, fy[q] - ny, fz[q] - nz};
      const Real b[3] = {fx[r] - nx, fy[r] - ny, fz[r] - nz};
      const Real cr[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                          a[0] * b[1] - a[1] * b[0]};
      const Real At = Real(0.5) * (cr[0] * ux + cr[1] * uy + cr[2] * uz);
      const Real aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
      const Real bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
      const Real ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      M2 += At / Real(6) * (aa + bb + ab);  // (A/12)(|a|²+|b|²+|a+b|²)
    }
    return M2;
  }

  /// Signed distance of the farthest live vertex BEYOND the half-space {x : pdir·x <= d}: positive
  /// means the plane would cut the cell (exactly ConvexCell::clip's commit test, in distance
  /// units), negative is the gap by which the plane misses the cell. Used to record NEAR-MISS
  /// candidates for the moving-point certificate (a face can be gained without either seed
  /// tripping the Verlet skin; the certificate re-tests these planes each step).
  KOKKOS_INLINE_FUNCTION Real planeGap(const Real pdir[3], Real d) const {
    const Real l2 = pdir[0] * pdir[0] + pdir[1] * pdir[1] + pdir[2] * pdir[2];
    if (!(l2 > Real(0)))
      return Real(-1e30);
    Real m = Real(-1e30);
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real s = pdir[0] * vx[t] + pdir[1] * vy[t] + pdir[2] * vz[t] - d;
      if (s > m)
        m = s;
    }
    return m / Kokkos::sqrt(l2);
  }

  /// Make this cell a copy of `o`: the planes and triangles in use, not the unused slots. A copy
  /// of a cell inside a device kernel must be made with this, never with `=` or a copy
  /// constructor. nvcc 13.5 drops the pair `saved = c; ...; c = saved;` for a large struct: the PTX
  /// holds neither copy and the restore does nothing, without a warning, at -O3 and also at -O0.
  /// In a 20-line program 9920 bytes are right and 10000 bytes wrong. ConvexCell<double, 128, 256>
  /// has 11792 bytes, the production 64/112 has 5456. Guarded by test_wall_clip_capacity.
  KOKKOS_INLINE_FUNCTION void copyFrom(const ConvexCell& o) {
    np = o.np;
    nt = o.nt;
    overflow = o.overflow;
    degenerate = o.degenerate;
    for (int k = 0; k < o.np; ++k) {
      n[k][0] = o.n[k][0];
      n[k][1] = o.n[k][1];
      n[k][2] = o.n[k][2];
      nn[k] = o.nn[k];
      pnbr[k] = o.pnbr[k];
    }
    for (int t = 0; t < o.nt; ++t) {
      t0[t] = o.t0[t];
      t1[t] = o.t1[t];
      t2[t] = o.t2[t];
      vx[t] = o.vx[t];
      vy[t] = o.vy[t];
      vz[t] = o.vz[t];
      alive[t] = o.alive[t];
    }
    if constexpr (TrackAdj)
      for (int e = 0; e < 3 * o.nt; ++e)
        adj[e] = o.adj[e];
  }

  /// Drop every plane (k >= 6) that no LIVE triangle references and renumber the survivors in
  /// place, freeing plane slots. The clip commits every candidate that cut at the time, so a
  /// finished Voronoi cell typically holds 2-3x more committed planes than faces; an SDF wall clip
  /// that then adds up to kMaxWallPlanes tangent planes can run the cell into the MAXP cap (an
  /// overflow the cold build reported as a silent zero-volume cell). Geometry and topology are
  /// unchanged (only indices move); `adj` holds triangle indices so it is untouched; dead triangles
  /// keep stale plane indices (never read). Returns the number of planes removed.
  KOKKOS_INLINE_FUNCTION int compactPlanes() {
    unsigned char used[MAXP];
    if (np > MAXP)  // never true (clip caps np at MAXP); bounds the loops for the compiler
      np = MAXP;
    for (int k = 0; k < np; ++k)
      used[k] = (k < 6) ? 1 : 0;
    for (int t = 0; t < nt; ++t)
      if (alive[t]) {
        used[t0[t]] = 1;
        used[t1[t]] = 1;
        used[t2[t]] = 1;
      }
    unsigned char map[MAXP];
    int m = 0;
    for (int k = 0; k < np; ++k) {
      if (!used[k]) {
        map[k] = 0;
        continue;
      }
      map[k] = (unsigned char)m;
      if (m != k) {
        n[m][0] = n[k][0];
        n[m][1] = n[k][1];
        n[m][2] = n[k][2];
        nn[m] = nn[k];
        pnbr[m] = pnbr[k];
      }
      ++m;
    }
    const int removed = np - m;
    if (removed > 0) {
      for (int t = 0; t < nt; ++t)
        if (alive[t]) {
          t0[t] = map[t0[t]];
          t1[t] = map[t1[t]];
          t2[t] = map[t2[t]];
        }
      np = m;
    }
    return removed;
  }

  /// Largest squared dual-vertex radius over live triangles (drives the security radius).
  /// FORCEINLINE here, in collectHorizon and in walkHorizon: in a large translation unit GCC stops
  /// inlining them, and a cold build takes 5 % longer.
  KOKKOS_FORCEINLINE_FUNCTION Real maxVertexRsq() const {
    Real m = 0;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      const Real r = vx[t] * vx[t] + vy[t] * vy[t] + vz[t] * vz[t];
      if (r > m)
        m = r;
    }
    return m;
  }

  /// Find a *live* triangle != self that contains both plane indices x and y. In a valid
  /// triangulation an interior edge is shared by exactly two triangles. Dead triangles
  /// (alive==false) keep stale plane indices, so they MUST be skipped or they create
  /// phantom horizon edges (the cascade bug). During a clip the about-to-be-removed
  /// triangles are still alive==true (removed only after horizon collection), so they are
  /// correctly considered here and rejected by the caller's kill[] test.
  KOKKOS_INLINE_FUNCTION int findSharing(int self, int x, int y) const {
    for (int s = 0; s < nt; ++s) {
      if (s == self || !alive[s])
        continue;
      const int a = t0[s], b = t1[s], c = t2[s];
      const bool hasX = (a == x || b == x || c == x);
      const bool hasY = (a == y || b == y || c == y);
      if (hasX && hasY)
        return s;
    }
    return -1;
  }

  /// Brute O(nt²) rebuild of the edge-adjacency table from triangle topology (via findSharing).
  /// Bootstrap (initBox) + fallback only, never in the hot path. No-op when !TrackAdj.
  KOKKOS_INLINE_FUNCTION void rebuildAdjacency() {
    if constexpr (TrackAdj) {
      for (int t = 0; t < nt; ++t) {
        if (!alive[t])
          continue;
        const int vt[3] = {t0[t], t1[t], t2[t]};
        for (int e = 0; e < 3; ++e)
          adj[t * 3 + e] = findSharing(t, vt[e], vt[(e + 1) % 3]);
      }
    }
  }

  /// DEBUG oracle: true iff `adj` is internally consistent for all live triangles (every entry
  /// points to a live triangle that actually shares the edge, and the back-link is symmetric).
  /// Every incremental stitch in clip must leave this true; assert it after each clip in debug
  /// builds. Trivially true when !TrackAdj.
  KOKKOS_INLINE_FUNCTION bool checkAdjacencyInvariant() const {
    if constexpr (!TrackAdj) {
      return true;
    } else {
      for (int t = 0; t < nt; ++t) {
        if (!alive[t])
          continue;
        const int vt[3] = {t0[t], t1[t], t2[t]};
        for (int e = 0; e < 3; ++e) {
          const int x = vt[e], y = vt[(e + 1) % 3];
          const int s = adj[t * 3 + e];
          if (s < 0 || s >= nt || !alive[s])
            return false;  // live target
          const int vs[3] = {t0[s], t1[s], t2[s]};
          const bool hasX = (vs[0] == x || vs[1] == x || vs[2] == x);
          const bool hasY = (vs[0] == y || vs[1] == y || vs[2] == y);
          if (!(hasX && hasY))
            return false;     // shares the edge
          bool back = false;  // symmetry
          for (int f = 0; f < 3; ++f)
            if (adj[s * 3 + f] == t)
              back = true;
          if (!back)
            return false;
        }
      }
      return true;
    }
  }

  /// Squared sine below which a fan corner counts as degenerate (see inconsistentFan): eps^(4/3)
  /// of the cell's precision (|sin| ~ 4e-11 in double, 2e-5 in float), so the error of keeping an
  /// on-plane vertex (<= sine x edge) stays far below the cell size while Cramer's error along the
  /// edge (eps / sine = eps^(1/3)) stays a fraction of it.
  static constexpr Real kFanSine2 = sizeof(Real) == sizeof(float) ? Real(6.0e-10) : Real(1.4e-21);

  /// Topology-oriented rule of the clip (Sugihara–Iri: the combinatorial structure first,
  /// floating point only a guide). A killed triangle (x, y, z) whose edge {x, y} is on the horizon
  /// spawns the fan triangle (x, y, p): the corner where the cell edge x∩y crosses the new plane
  /// p. In exact arithmetic p crosses that edge in the same sense as z bounds it (both corners lie
  /// on the edge, the killed one beyond p), so det(x, y, p) and det(x, y, z) share a sign: the
  /// new corner inherits the killed one's orientation, and the per-vertex geometry (which orients
  /// every corner by that sign) keeps summing over a consistently oriented closed surface.
  /// Exactly cospherical input (a seed set mirrored across a plane: four cells per edge, six per
  /// vertex) puts the edge, or the corner, ON p; only round-off then decided that the killed
  /// vertex is outside, and the fan corner is undefined (normals coplanar: Cramer returns the
  /// seed or a far point) or reversed (a corner twisted against its neighbours, which the
  /// per-vertex sums turn into an O(1) volume error with a perfectly valid-looking topology).
  /// The rule: such a vertex is ON the plane and is kept — the cut then leaves it in place, which
  /// is exact for a plane that only touches the cell there. Returns true iff the fan corner is
  /// not strictly of the killed corner's orientation with |sin| > sqrt(kFanSine2) (Cramer's
  /// error along the edge grows as eps / sine; keeping the vertex costs at most sine x edge).
  KOKKOS_INLINE_FUNCTION bool inconsistentFan(int x, int y, int z, int p) const {
    const Real* a = n[x];
    const Real* b = n[y];
    const Real d[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                       a[0] * b[1] - a[1] * b[0]};  // direction of the edge x∩y
    const Real dp = n[p][0] * d[0] + n[p][1] * d[1] + n[p][2] * d[2];  // det(x, y, p)
    const Real dz = n[z][0] * d[0] + n[z][1] * d[1] + n[z][2] * d[2];  // det(x, y, z)
    return !(dp * dz > Real(0)) ||
           dp * dp <= kFanSine2 * Kokkos::fabs(nn[x]) * Kokkos::fabs(nn[y]) * Kokkos::fabs(nn[p]);
  }

  KOKKOS_INLINE_FUNCTION bool anyKilled(const bool* kill) const {
    for (int t = 0; t < nt; ++t)
      if (kill[t])
        return true;
    return false;
  }

  /// Every alive triangle is killed (the clip's empty-cell outcome; O(nt), run only when a clip
  /// killed something and left no horizon).
  KOKKOS_INLINE_FUNCTION bool allLiveKilled(const bool* kill) const {
    for (int t = 0; t < nt; ++t)
      if (alive[t] && !kill[t])
        return false;
    return true;
  }

  /// Lean-path validity with the cheap cases first: a conflict region of one or two triangles is a
  /// disk iff its horizon has k + 2 edges (two triangles: adjacent, not disjoint); larger ones walk
  /// the horizon (simpleHorizonEdges).
  KOKKOS_INLINE_FUNCTION bool diskHorizon(int k, int H, const unsigned char* nA,
                                          const unsigned char* nB) const {
    return k <= 2 ? H == k + 2 : simpleHorizonEdges(nA, nB, H);
  }

  /// Validity of a cut (lean path): the horizon edges {nA[i], nB[i]} (unoriented — the box
  /// triangles are not consistently oriented) must form ONE simple cycle, i.e. the conflict region
  /// is a disk: every horizon plane on exactly two edges (no pinch) and a single loop (no second
  /// component or hole). Anything else would leave a non-manifold cell.
  KOKKOS_INLINE_FUNCTION bool simpleHorizonEdges(const unsigned char* nA, const unsigned char* nB,
                                                 int H) const {
    if (H < 3)
      return false;
    // e1/e2[p] = 1 + the (at most two) horizon edges at plane p; then follow the chain once.
    unsigned short e1[MAXP], e2[MAXP];
    for (int i = 0; i < H; ++i)
      e1[nA[i]] = e2[nA[i]] = e1[nB[i]] = e2[nB[i]] = 0;
    for (int i = 0; i < H; ++i) {
      const int ends[2] = {nA[i], nB[i]};
      for (int k = 0; k < 2; ++k) {
        const int p = ends[k];
        if (!e1[p])
          e1[p] = (unsigned short)(i + 1);
        else if (!e2[p])
          e2[p] = (unsigned short)(i + 1);
        else
          return false;  // a pinch: plane p on three or more horizon edges
      }
    }
    int prev = 0, cur = nB[0], steps = 1;
    while (cur != nA[0]) {
      const int nx = (e1[cur] - 1 == prev ? e2[cur] : e1[cur]) - 1;
      if (nx < 0 || ++steps > H)
        return false;
      cur = (nA[nx] == cur) ? nB[nx] : nA[nx];
      prev = nx;
    }
    return steps == H;  // one loop through every edge
  }

  /// Validity of a cut (TrackAdj path): the walked cycle hA[0..H) must visit each plane once and
  /// cover EVERY horizon edge of the conflict region (a second component or a hole has edges the
  /// walk from one start never reaches).
  KOKKOS_INLINE_FUNCTION bool simpleHorizonCycle(const bool* kill, const int* hA, int H) const {
    if constexpr (TrackAdj) {
      if (H < 3)
        return false;
      unsigned char seen[MAXP];
      for (int i = 0; i < H; ++i)
        seen[hA[i]] = 0;
      for (int i = 0; i < H; ++i)
        if (seen[hA[i]]++)
          return false;
      int total = 0;
      for (int t = 0; t < nt; ++t)
        if (kill[t])
          for (int e = 0; e < 3; ++e) {
            const int s = adj[t * 3 + e];
            total += (s >= 0 && alive[s] && !kill[s]) ? 1 : 0;
          }
      return total == H;
    } else {
      (void)kill;
      (void)hA;
      return H >= 3;
    }
  }

  KOKKOS_INLINE_FUNCTION int allocTri() {
    for (int s = 0; s < nt; ++s)
      if (!alive[s])
        return s;
    if (nt < MAXT)
      return nt++;
    overflow = true;
    return -1;
  }

  /// Add a plane for neighbour `nbr` and clip the cell by it. The plane is passed in
  /// (direction, offset) form `{x : pdir·x <= d}`, either sign of d; it is stored sign-safe by
  /// setHalfSpace (outward n = (|d|/|pdir|²)·pdir, nn = sign(d)|n|²), so the seed need not lie
  /// inside its cell (a power seed with d < 0). Returns true if the cell was modified. The plane
  /// is only committed if it actually cuts (so redundant candidates don't grow `np`). A plane
  /// that strictly takes every live vertex EMPTIES the cell (nt = 0, plane not committed,
  /// returns true): the power cell is empty, decided by the same sign tests as every cut.
  /// `gapOut` (optional): the signed distance of the farthest live vertex beyond the plane —
  /// the commit test's own maximum, in distance units (== planeGap(pdir, d)); negative when the
  /// plane misses the cell. The near-miss recording reads it instead of re-scanning the vertices.
  KOKKOS_INLINE_FUNCTION bool clip(const Real pdir[3], Real d, int nbr, Real* gapOut = nullptr) {
    // The plane list keeps every plane that cut when it was committed, including those a later
    // plane made redundant (no live triangle any more) — typically 2–3× the face count. At the
    // cap, drop those first (compactPlanes: geometry and topology unchanged, indices renumbered)
    // and overflow only if the LIVE planes fill MAXP. Without this the overflow depended on the
    // insertion order: a 29-face cell committed 59 planes in one gather order and 64 in another
    // (thread-scheduling of the counting-sort scatter), and was silently published with zero
    // volume in the latter. Callers holding plane indices across a clip must keep headroom
    // (clipCellAgainstSdf compacts up front for exactly that reason).
    if (np >= MAXP && compactPlanes() == 0) {
      overflow = true;
      if (gapOut)
        *gapOut = Real(-1e30);
      return false;
    }
    const int pi = np;  // tentative index
    setHalfSpace(pi, pdir, d);
    pnbr[pi] = nbr;

    // Mark triangles whose dual vertex is outside the new half-space (n·v > nn).
    bool kill[MAXT];
    int nk = 0;  // killed triangles
    Real smax = Real(-1e30);
    for (int t = 0; t < nt; ++t) {
      kill[t] = false;
      if (!alive[t])
        continue;
      const Real s = n[pi][0] * vx[t] + n[pi][1] * vy[t] + n[pi][2] * vz[t] - nn[pi];
      if (s > smax)
        smax = s;
      if (s > 0) {
        kill[t] = true;
        ++nk;
      }
    }
    if (gapOut) {  // s = n·v − nn is |n| times the distance beyond the plane
      const Real nl = planeDistance(pi);
      *gapOut = nl > Real(0) ? smax / nl : Real(-1e30);
    }
    if (nk == 0)
      return false;  // candidate does not cut -> no-op, plane not committed

    // The conflict region K (the killed triangles) must be a disk whose fan corners inherit the
    // killed corners' orientation. The signs above give that for every generic cut; on
    // (near-)cospherical input the round-off-decided vertices can break it, and the topology
    // decides instead: first per horizon edge (inconsistentFan, inside the collection), then — if
    // K is still not a disk — by regrowing it from the outermost vertex (growDisk).
    if constexpr (!TrackAdj) {
      // ---- Lean path: collect the horizon by findSharing, then retriangulate. For each killed
      // triangle edge whose sharing triangle survives, the new plane gets a triangle (x, y, pi).
      // Collect first, then mutate.
      unsigned char nA[MAXT], nB[MAXT];
      // (no horizon with something killed <=> every live vertex killed: the cell is empty)
      int nnew = collectHorizon(kill, pi, nA, nB, nk);
      if (!overflow && nnew > 0 && !diskHorizon(nk, nnew, nA, nB)) {
        degenerate = true;
        nk = growDisk(kill, pi);
        nnew = collectHorizon(kill, pi, nA, nB, nk);
        if (!overflow && nnew > 0 && !diskHorizon(nk, nnew, nA, nB))
          overflow = true;  // cannot happen (growDisk builds a disk): report, never publish
      }
      if (nnew == 0 && !anyKilled(kill))
        return false;  // every outside vertex lay on the plane: it only touches the cell
      if (nnew == 0 && allLiveKilled(kill)) {
        nt = 0;  // every live vertex strictly outside: the (power) cell is empty
        return true;
      }
      np = pi + 1;  // commit the plane
      if (nnew == 0)
        overflow = true;  // killed, no horizon, yet a survivor: broken triangulation, never publish
      if (overflow)
        return true;
      // Remove killed triangles.
      for (int t = 0; t < nt; ++t)
        if (kill[t])
          alive[t] = false;
      // Add the new fan around plane pi.
      for (int i = 0; i < nnew; ++i) {
        const int slot = allocTri();
        if (slot < 0)
          break;
        t0[slot] = nA[i];
        t1[slot] = nB[i];
        t2[slot] = (unsigned char)pi;
        alive[slot] = true;
        computeVertex(slot);
      }
    } else {
      // ---- TrackAdj path: walk the conflict-region boundary as ONE oriented cycle via `adj`
      // (O(conflict), no findSharing), then stitch the new fan's adjacency in O(1) per edge. ----
      int hA[MAXT], hB[MAXT], hSurv[MAXT],
          hBack[MAXT];  // horizon edge {A,B}, survivor across it, slot back
      int H = walkHorizon(kill, pi, hA, hB, hSurv, hBack, nk);
      if (!overflow && H > 0 && !(nk <= 2 ? H == nk + 2 : simpleHorizonCycle(kill, hA, H))) {
        degenerate = true;
        nk = growDisk(kill, pi);
        H = walkHorizon(kill, pi, hA, hB, hSurv, hBack, nk);
        if (!overflow && H > 0 && !(nk <= 2 ? H == nk + 2 : simpleHorizonCycle(kill, hA, H)))
          overflow = true;  // cannot happen (growDisk builds a disk): report, never publish
      }
      if (H == 0 && !anyKilled(kill))
        return false;  // every outside vertex lay on the plane: it only touches the cell
      if (H == 0 && allLiveKilled(kill)) {
        nt = 0;  // every live vertex strictly outside: the (power) cell is empty
        return true;
      }
      np = pi + 1;  // commit the plane
      if (H == 0)
        overflow = true;  // killed, no horizon, yet a survivor: broken triangulation, never publish
      if (overflow)
        return true;

      // Remove killed triangles (frees their slots for the fan via allocTri).
      for (int t = 0; t < nt; ++t)
        if (kill[t])
          alive[t] = false;
      // Allocate the whole fan first (so τ_{i±1} cross-references resolve), then set topology +
      // adjacency.
      int tau[MAXT];
      bool ok = true;
      for (int i = 0; i < H && ok; ++i) {
        tau[i] = allocTri();
        if (tau[i] < 0)
          ok = false;
        else
          alive[tau[i]] = true;  // reserve the slot so allocTri doesn't hand it out again
      }
      if (ok) {
        for (int i = 0; i < H; ++i) {
          const int s = tau[i];
          t0[s] = (unsigned char)hA[i];
          t1[s] = (unsigned char)hB[i];
          t2[s] = (unsigned char)pi;
          alive[s] = true;
          computeVertex(s);
          adj[s * 3 + 0] = hSurv[i];  // slot 0 = edge {A_i,B_i} -> survivor across the horizon
          adj[s * 3 + 1] = tau[(i + 1) % H];      // slot 1 = edge {B_i,P}   -> next fan triangle
          adj[s * 3 + 2] = tau[(i - 1 + H) % H];  // slot 2 = edge {P,A_i}   -> prev fan triangle
          adj[hSurv[i] * 3 + hBack[i]] = s;  // back-patch the survivor's slot to this fan triangle
        }
      }
    }
    return true;
  }

  /// Lean-path horizon of the conflict region `kill` for plane pi: every edge {x, y} of a killed
  /// triangle whose sharing triangle survives, into nA/nB; returns their count. A killed triangle
  /// that fails inconsistentFan on one of its horizon edges is kept (it is ON the plane) and the
  /// collection restarts — at most once per killed triangle.
  KOKKOS_FORCEINLINE_FUNCTION int collectHorizon(bool* kill, int pi, unsigned char* nA,
                                                 unsigned char* nB, int& nk) {
    int nnew = 0;
    bool redo = true;
    while (redo) {
      redo = false;
      nnew = 0;
      for (int t = 0; t < nt && !redo; ++t) {
        if (!kill[t])
          continue;
        const int vtx[3] = {t0[t], t1[t], t2[t]};
        for (int e = 0; e < 3; ++e) {
          const int x = vtx[e], y = vtx[(e + 1) % 3];
          const int other = findSharing(t, x, y);
          if (other >= 0 && !kill[other]) {
            if (inconsistentFan(x, y, vtx[(e + 2) % 3], pi)) {
              kill[t] = false;  // t is ON the plane: keep it
              --nk;
              degenerate = true;
              redo = true;
              break;
            }
            if (nnew < MAXT) {
              nA[nnew] = (unsigned char)x;
              nB[nnew] = (unsigned char)y;
              ++nnew;
            } else {
              overflow = true;
            }
          }
        }
      }
    }
    return nnew;
  }

  /// TrackAdj-path horizon: walk the boundary of the conflict region `kill` as one oriented cycle
  /// through `adj` (pivoting around each horizon vertex through the killed triangles), recording
  /// edge {A,B}, the survivor across it and the survivor's slot back. Returns the cycle length (0
  /// when no killed triangle has a surviving neighbour). As collectHorizon, a killed triangle that
  /// fails inconsistentFan is kept and the walk restarts. Only the cycle through the first
  /// boundary edge is walked; simpleHorizonCycle checks that it is the whole boundary.
  KOKKOS_FORCEINLINE_FUNCTION int walkHorizon(bool* kill, int pi, int* hA, int* hB, int* hSurv,
                                              int* hBack, int& nk) {
    if constexpr (TrackAdj) {
      int H = 0;
      bool redo = true;
      while (redo) {
        redo = false;
        H = 0;
        // Start edge: a killed triangle with a surviving neighbour across some slot.
        int t0k = -1, e0 = -1;
        for (int t = 0; t < nt && t0k < 0; ++t) {
          if (!kill[t])
            continue;
          for (int e = 0; e < 3; ++e) {
            const int s = adj[t * 3 + e];
            if (s >= 0 && alive[s] && !kill[s]) {
              t0k = t;
              e0 = e;
              break;
            }
          }
        }
        if (t0k < 0)
          return 0;
        const int vstart[3] = {t0[t0k], t1[t0k], t2[t0k]};
        int A = vstart[e0], B = vstart[(e0 + 1) % 3];
        int tt = t0k, ee = e0;
        const int guardMax = 6 * nt + 12;
        int guard = 0;
        do {
          const int C = (t0[tt] != A && t0[tt] != B)   ? t0[tt]
                        : (t1[tt] != A && t1[tt] != B) ? t1[tt]
                                                       : t2[tt];
          if (inconsistentFan(A, B, C, pi)) {
            kill[tt] = false;  // tt is ON the plane: keep it, restart the walk
            --nk;
            degenerate = true;
            redo = true;
            break;
          }
          const int surv = adj[tt * 3 + ee];
          int back = 0;
          for (int f = 0; f < 3; ++f)
            if (adj[surv * 3 + f] == tt) {
              back = f;
              break;
            }
          if (H < MAXT) {
            hA[H] = A;
            hB[H] = B;
            hSurv[H] = surv;
            hBack[H] = back;
            ++H;
          } else {
            overflow = true;
            break;
          }
          // Pivot around vertex B, rotating through killed triangles, until we exit to the next
          // survivor.
          const int pivot = B;
          int rt = tt, arrival = ee, rotGuard = 0;
          while (true) {
            const int rv[3] = {t0[rt], t1[rt], t2[rt]};
            const int lv = (rv[0] == pivot)   ? 0
                           : (rv[1] == pivot) ? 1
                                              : 2;  // local index of pivot in rt
            const int crossSlot = (arrival == lv) ? (lv + 2) % 3 : lv;  // the OTHER B-edge of rt
            const int rn = adj[rt * 3 + crossSlot];
            if (rn >= 0 && kill[rn]) {  // still inside the conflict region: keep rotating around B
              int f = (adj[rn * 3 + 0] == rt) ? 0 : (adj[rn * 3 + 1] == rt) ? 1 : 2;
              rt = rn;
              arrival = f;
              if (++rotGuard > guardMax) {
                overflow = true;
                break;
              }
              continue;
            }
            // rn survives -> edge crossSlot of rt is the next horizon edge, oriented out of the
            // pivot.
            const int u = rv[crossSlot], w = rv[(crossSlot + 1) % 3];
            A = pivot;
            B = (u == pivot) ? w : u;
            tt = rt;
            ee = crossSlot;
            break;
          }
          if (overflow)
            break;
          if (++guard > guardMax) {
            overflow = true;
            break;
          }
        } while (!(tt == t0k && ee == e0));
      }
      return H;
    } else {
      (void)kill, (void)pi, (void)hA, (void)hB, (void)hSurv, (void)hBack, (void)nk;
      return 0;
    }
  }

  /// Neighbour of triangle t across its edge slot e (slot convention of `adj`).
  KOKKOS_INLINE_FUNCTION int across(int t, int e) const {
    if constexpr (TrackAdj) {
      return adj[t * 3 + e];
    } else {
      const int vt[3] = {t0[t], t1[t], t2[t]};
      return findSharing(t, vt[e], vt[(e + 1) % 3]);
    }
  }

  /// Fallback of the clip when the round-off conflict region is not a disk (a cospherical cut
  /// whose on-plane vertices were split inconsistently): rebuild K inside the sign-based set,
  /// growing it from the outermost vertex, most-outside first, adding a triangle only when K stays
  /// a disk with a simple boundary — it shares exactly one edge with K and its third plane is not
  /// yet on K, or two edges (closing a notch) while the boundary keeps >= 3 edges — and every new
  /// horizon edge passes inconsistentFan. What is left out lay on the plane to round-off. Never
  /// reached on generic input; O(nt^2) lookups per round when it is.
  ///
  /// An edge to a candidate not yet in K is exempt from inconsistentFan while K grows (the
  /// candidate may still join and close it), so a grown K is checked once more: an edge to a
  /// candidate that never joined is a horizon edge like any other, and the horizon walk would
  /// keep K's triangle on it (inconsistentFan), breaking the disk (measured: a near-lattice
  /// power cell published empty as an overflow). Such a candidate is glued to K by an undefined
  /// fan corner yet cannot join, so it stays on the plane; it leaves the candidate set — every
  /// triangle bordering it then fails fanOk too — and K is regrown. Each round drops one
  /// candidate, so at most nt rounds.
  KOKKOS_INLINE_FUNCTION int growDisk(bool* kill, int pi) {
    bool cand[MAXT];
    Real sv[MAXT];  // the cut's slack: > 0 on the candidates (the clip killed only s > 0), else 0
    for (int t = 0; t < nt; ++t) {
      sv[t] = kill[t] ? n[pi][0] * vx[t] + n[pi][1] * vy[t] + n[pi][2] * vz[t] - nn[pi] : Real(0);
      kill[t] = false;
    }
    unsigned char touch[MAXP];
    for (int round = 0; round <= nt; ++round) {
      for (int t = 0; t < nt; ++t) {
        cand[t] = sv[t] > Real(0);
        kill[t] = false;
      }
      for (int k = 0; k < np; ++k)
        touch[k] = 0;
      int H = 0;  // boundary length of K
      int k = 0;  // its triangle count (returned)
      for (bool first = true;; first = false) {
        int pick = -1, pickM = 0;
        for (int t = 0; t < nt; ++t) {
          if (!cand[t] || (pick >= 0 && sv[t] <= sv[pick]))
            continue;
          const int ut[3] = {t0[t], t1[t], t2[t]};
          int mt = 0, shared = 0;
          bool fanOk = true;
          for (int e = 0; e < 3; ++e) {
            const int o = across(t, e);
            if (o >= 0 && kill[o]) {
              ++mt;
              shared = e;
            } else if (!(o >= 0 && cand[o]) &&
                       inconsistentFan(ut[e], ut[(e + 1) % 3], ut[(e + 2) % 3], pi)) {
              fanOk = false;  // a survivor's edge: horizon for good (edges to candidates may close)
            }
          }
          const bool disk =
              first ? mt == 0 : (mt == 1 && !touch[ut[(shared + 2) % 3]]) || (mt == 2 && H > 3);
          if (fanOk && disk) {
            pick = t;
            pickM = mt;
          }
        }
        if (pick < 0)
          break;
        ++k;
        kill[pick] = true;
        cand[pick] = false;
        H += 3 - 2 * pickM;
        touch[t0[pick]] = touch[t1[pick]] = touch[t2[pick]] = 1;
      }
      // the deferred edges: K's edges to candidates that never joined
      int stay = -1;
      for (int t = 0; t < nt && stay < 0; ++t) {
        if (!kill[t])
          continue;
        const int ut[3] = {t0[t], t1[t], t2[t]};
        for (int e = 0; e < 3; ++e) {
          const int o = across(t, e);
          if (o >= 0 && cand[o] && inconsistentFan(ut[e], ut[(e + 1) % 3], ut[(e + 2) % 3], pi)) {
            stay = o;
            break;
          }
        }
      }
      if (stay < 0)
        return k;
      sv[stay] = Real(0);
    }
    for (int t = 0; t < nt; ++t)  // unreachable: every round drops a candidate
      kill[t] = false;
    return 0;
  }

  KOKKOS_INLINE_FUNCTION bool empty() const {
    for (int t = 0; t < nt; ++t)
      if (alive[t])
        return false;
    return true;
  }

  KOKKOS_INLINE_FUNCTION int countFaces() const {
    int nf = 0;
    for (int k = 0; k < np; ++k) {
      bool used = false;
      for (int t = 0; t < nt && !used; ++t)
        if (alive[t] && (t0[t] == k || t1[t] == k || t2[t] == k))
          used = true;
      if (used)
        ++nf;
    }
    return nf;
  }

  static constexpr int MAXFV = 28;  // max vertices on one face polygon

  /// Face k's vertices as TRIANGLE INDICES (the alive dual triangles containing plane k), ordered
  /// CCW around the face normal (insertion sort by the diamond pseudo-angle about the face
  /// centroid — monotonic in the true angle, no atan2). Returns the count, or <3 if k is not a
  /// (≥triangle) face. The index form is what a watertight polyhedron export needs (a vertex is
  /// shared by its faces by triangle index); faceOrdered gathers the coordinates from it.
  KOKKOS_INLINE_FUNCTION int faceOrderedIdx(int k, int out[MAXFV]) const {
    int m = 0;
    Real fx[MAXFV], fy[MAXFV], fz[MAXFV];
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      if (t0[t] != k && t1[t] != k && t2[t] != k)
        continue;
      if (m < MAXFV) {
        out[m] = t;
        fx[m] = vx[t];
        fy[m] = vy[t];
        fz[m] = vz[t];
        ++m;
      }
    }
    if (m < 3)
      return m;
    const Real nx = n[k][0], ny = n[k][1], nz = n[k][2];
    const Real nlen = Kokkos::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen == Real(0))
      return 0;
    const Real un[3] = {nx / nlen, ny / nlen, nz / nlen};
    Real e1[3];
    if (Kokkos::fabs(un[0]) <= Kokkos::fabs(un[1]) && Kokkos::fabs(un[0]) <= Kokkos::fabs(un[2])) {
      e1[0] = 0;
      e1[1] = -un[2];
      e1[2] = un[1];
    } else if (Kokkos::fabs(un[1]) <= Kokkos::fabs(un[2])) {
      e1[0] = -un[2];
      e1[1] = 0;
      e1[2] = un[0];
    } else {
      e1[0] = -un[1];
      e1[1] = un[0];
      e1[2] = 0;
    }
    const Real e1l = Kokkos::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    e1[0] /= e1l;
    e1[1] /= e1l;
    e1[2] /= e1l;
    const Real e2[3] = {un[1] * e1[2] - un[2] * e1[1], un[2] * e1[0] - un[0] * e1[2],
                        un[0] * e1[1] - un[1] * e1[0]};
    Real cx = 0, cy = 0, cz = 0;
    for (int i = 0; i < m; ++i) {
      cx += fx[i];
      cy += fy[i];
      cz += fz[i];
    }
    cx /= m;
    cy /= m;
    cz /= m;
    Real ang[MAXFV];
    for (int i = 0; i < m; ++i) {
      const Real dx = fx[i] - cx, dy = fy[i] - cy, dz = fz[i] - cz;
      const Real px = dx * e1[0] + dy * e1[1] + dz * e1[2];  // in-plane coords
      const Real py = dx * e2[0] + dy * e2[1] + dz * e2[2];
      // diamond pseudo-angle: monotonic in true angle, in [0,4), NO atan2 (transcendental)
      const Real s = Kokkos::fabs(px) + Kokkos::fabs(py);
      const Real t = (s > Real(0)) ? py / s : Real(0);  // [-1,1]
      ang[i] = (px < Real(0)) ? (Real(2) - t) : (py < Real(0) ? Real(4) + t : t);
    }
    for (int i = 1; i < m; ++i) {
      const Real ka = ang[i];
      const int ki = out[i];
      int j = i - 1;
      while (j >= 0 && ang[j] > ka) {
        ang[j + 1] = ang[j];
        out[j + 1] = out[j];
        --j;
      }
      ang[j + 1] = ka;
      out[j + 1] = ki;
    }
    return m;
  }

  /// Gather face k's vertices (the alive dual triangles containing plane k) and order them
  /// CCW around the face normal — faceOrderedIdx's order, as coordinates. Returns the count, or
  /// <3 if k is not a (≥triangle) face. Shared by volume() and facetGeometry() — the G0/G1/G2
  /// geometry tiers all start here.
  KOKKOS_INLINE_FUNCTION int faceOrdered(int k, Real fx[MAXFV], Real fy[MAXFV],
                                         Real fz[MAXFV]) const {
    int idx[MAXFV];
    const int m = faceOrderedIdx(k, idx);
    for (int i = 0; i < m; ++i) {
      fx[i] = vx[idx[i]];
      fy[i] = vy[idx[i]];
      fz[i] = vz[idx[i]];
    }
    return m;
  }

  /// Polygon area vector (0.5 Σ vi × v(i+1)) of an ordered face.
  KOKKOS_INLINE_FUNCTION static void polyAreaVec(const Real fx[], const Real fy[], const Real fz[],
                                                 int m, Real A[3]) {
    Real ax = 0, ay = 0, az = 0;
    for (int i = 0; i < m; ++i) {
      const int j = (i + 1 == m) ? 0 : i + 1;
      ax += fy[i] * fz[j] - fz[i] * fy[j];
      ay += fz[i] * fx[j] - fx[i] * fz[j];
      az += fx[i] * fy[j] - fy[i] * fx[j];
    }
    A[0] = Real(0.5) * ax;
    A[1] = Real(0.5) * ay;
    A[2] = Real(0.5) * az;
  }

  static constexpr int MAXSV = 2 * MAXFV;  ///< max vertices on a cross-section polygon

  /// Cross-section of the cell by the plane {x : (x - p0)·u = 0}: the convex polygon the plane cuts
  /// out. Enumerates the cell's primal EDGES straight from the dual triangles — an edge is a pair
  /// of alive triangles sharing exactly two planes (each edge is then their two endpoints, found
  /// exactly once) — and collects the point where each edge crosses the plane, then orders the
  /// crossings CCW in the plane (same in-plane basis + diamond pseudo-angle as faceOrdered). This
  /// never relies on face watertightness, so it tiles a cross-section exactly where a face-by-face
  /// slice drops facets. Coordinates are in the cell's own frame (dual-vertex frame, i.e.
  /// seed-relative). Returns the vertex count m (0 or <3 if the plane misses/grazes the cell; -1 on
  /// MAXSV overflow — caller skips).
  KOKKOS_INLINE_FUNCTION int sectionPolygon(const Real p0[3], const Real u[3], Real px[MAXSV],
                                            Real py[MAXSV], Real pz[MAXSV]) const {
    int m = 0;
    for (int i = 0; i < nt; ++i) {
      if (!alive[i])
        continue;
      const Real di = (vx[i] - p0[0]) * u[0] + (vy[i] - p0[1]) * u[1] + (vz[i] - p0[2]) * u[2];
      const unsigned char a0 = t0[i], a1 = t1[i], a2 = t2[i];
      for (int j = i + 1; j < nt; ++j) {
        if (!alive[j])
          continue;
        const unsigned char b0 = t0[j], b1 = t1[j], b2 = t2[j];
        const int common = (a0 == b0) + (a0 == b1) + (a0 == b2) + (a1 == b0) + (a1 == b1) +
                           (a1 == b2) + (a2 == b0) + (a2 == b1) + (a2 == b2);
        if (common != 2)
          continue;  // not an edge (a primal edge = two triangles sharing exactly two planes)
        const Real dj = (vx[j] - p0[0]) * u[0] + (vy[j] - p0[1]) * u[1] + (vz[j] - p0[2]) * u[2];
        if ((di > Real(0)) == (dj > Real(0)))
          continue;  // both endpoints on the same side -> edge doesn't cross the plane
        const Real denom = di - dj;
        if (denom == Real(0))
          continue;
        const Real tt = di / denom;
        if (m >= MAXSV)
          return -1;
        px[m] = vx[i] + tt * (vx[j] - vx[i]);
        py[m] = vy[i] + tt * (vy[j] - vy[i]);
        pz[m] = vz[i] + tt * (vz[j] - vz[i]);
        ++m;
      }
    }
    if (m < 3)
      return m;
    const Real ulen = Kokkos::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (ulen == Real(0))
      return 0;
    const Real un[3] = {u[0] / ulen, u[1] / ulen, u[2] / ulen};
    Real e1[3];
    if (Kokkos::fabs(un[0]) <= Kokkos::fabs(un[1]) && Kokkos::fabs(un[0]) <= Kokkos::fabs(un[2])) {
      e1[0] = 0;
      e1[1] = -un[2];
      e1[2] = un[1];
    } else if (Kokkos::fabs(un[1]) <= Kokkos::fabs(un[2])) {
      e1[0] = -un[2];
      e1[1] = 0;
      e1[2] = un[0];
    } else {
      e1[0] = -un[1];
      e1[1] = un[0];
      e1[2] = 0;
    }
    const Real e1l = Kokkos::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    e1[0] /= e1l;
    e1[1] /= e1l;
    e1[2] /= e1l;
    const Real e2[3] = {un[1] * e1[2] - un[2] * e1[1], un[2] * e1[0] - un[0] * e1[2],
                        un[0] * e1[1] - un[1] * e1[0]};
    Real cx = 0, cy = 0, cz = 0;
    for (int i = 0; i < m; ++i) {
      cx += px[i];
      cy += py[i];
      cz += pz[i];
    }
    cx /= m;
    cy /= m;
    cz /= m;
    Real ang[MAXSV];
    for (int i = 0; i < m; ++i) {
      const Real dx = px[i] - cx, dy = py[i] - cy, dz = pz[i] - cz;
      const Real qx = dx * e1[0] + dy * e1[1] + dz * e1[2];
      const Real qy = dx * e2[0] + dy * e2[1] + dz * e2[2];
      const Real s = Kokkos::fabs(qx) + Kokkos::fabs(qy);
      const Real tt = (s > Real(0)) ? qy / s : Real(0);
      ang[i] = (qx < Real(0)) ? (Real(2) - tt) : (qy < Real(0) ? Real(4) + tt : tt);
    }
    for (int i = 1; i < m; ++i) {
      Real ka = ang[i], kx = px[i], ky = py[i], kz = pz[i];
      int j = i - 1;
      while (j >= 0 && ang[j] > ka) {
        ang[j + 1] = ang[j];
        px[j + 1] = px[j];
        py[j + 1] = py[j];
        pz[j + 1] = pz[j];
        --j;
      }
      ang[j + 1] = ka;
      px[j + 1] = kx;
      py[j + 1] = ky;
      pz[j + 1] = kz;
    }
    return m;
  }

  /// Cell volume (G1): V = (1/3) Σ_faces h_k · area_k with the SIGNED support h_k (the seed's
  /// signed distance to plane k, negative where the seed lies outside its cell).
  KOKKOS_INLINE_FUNCTION Real volume() const {
    Real vol = 0;
    Real fx[MAXFV], fy[MAXFV], fz[MAXFV];
    for (int k = 0; k < np; ++k) {
      const int m = faceOrdered(k, fx, fy, fz);
      if (m < 3)
        continue;
      Real A[3];
      polyAreaVec(fx, fy, fz, m, A);
      const Real area = Kokkos::sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2]);
      const Real support = signedSupport(k);  // signed seed->plane distance
      vol += support * area;
    }
    return vol * (Real(1) / Real(3));
  }

  // ---- Vertex-local, SORT-FREE geometry (Ray/Sokolov/Lefebvre/Lévy TOG 2018; geogram ConvexCell)
  // ---- Plane stored as the outward (non-unit) normal n with half-space {x : n·x ≤ nn},
  // nn = σ|n|²; the foot of the perpendicular from the origin onto the plane (the facet point) is
  // q = σn, and |n| is the origin→plane distance (σ = −1 only for a power seed outside its cell).
  // Role rule: half-space tests, Cramer and orientations read n; any use of a plane as a POINT
  // (cone apex, centroid, moment arm) reads q; |n|² normalisations read |nn|. Volume by the
  // divergence theorem, coning every boundary flag (facet q_i, edge foot f, vertex v) to the
  // origin: each tetra (0,q_i,f,v) is LOCAL to one vertex + its 3 planes, and the signed sum is
  // exact even when feet fall outside their faces or the origin outside the cell. No vertex
  // ordering, no adjacency — a pure per-vertex scatter.

  /// Outward normal n_k of plane k (stored directly, so just a copy). It is the foot point only
  /// when σ_k = +1; a formula that needs the plane as a point reads footPoint.
  KOKKOS_INLINE_FUNCTION void planeN(int k, Real out[3]) const {
    out[0] = n[k][0];
    out[1] = n[k][1];
    out[2] = n[k][2];
  }
  KOKKOS_INLINE_FUNCTION static void xprod(const Real a[3], const Real b[3], Real o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
  }
  KOKKOS_INLINE_FUNCTION static Real dot3(const Real a[3], const Real b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  KOKKOS_INLINE_FUNCTION static Real det3(const Real a[3], const Real b[3], const Real c[3]) {
    Real bc[3];
    xprod(b, c, bc);
    return dot3(a, bc);
  }
  /// foot of the perpendicular from v onto the edge line of direction ck: v − (v·ck/ck·ck) ck.
  KOKKOS_INLINE_FUNCTION static void edgeFoot(const Real v[3], const Real ck[3], Real f[3]) {
    const Real c2 = dot3(ck, ck), s = (c2 > Real(0)) ? dot3(v, ck) / c2 : Real(0);
    f[0] = v[0] - s * ck[0];
    f[1] = v[1] - s * ck[1];
    f[2] = v[2] - s * ck[2];
  }

  /// Cell volume (G1) by the vertex-local flag/divergence sum — NO ordering, NO adjacency, NO
  /// atan2, NO findSharing. One pass over vertices; each contributes 3 signed determinants.
  KOKKOS_INLINE_FUNCTION Real volumePerVertex() const {
    Real vol = 0;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      Real n1[3], n2[3], n3[3];
      planeN(t0[t], n1);
      planeN(t1[t], n2);
      planeN(t2[t], n3);
      Real q1[3], q2[3], q3[3];  // foot points (cone apexes)
      footPoint(t0[t], q1);
      footPoint(t1[t], q2);
      footPoint(t2[t], q3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      Real D = dot3(n1, c1);
      if (D < Real(0))  // canonical order D>0: swap (n2,n3), (c2,c3), (q2,q3); v unchanged
        for (int a = 0; a < 3; ++a) {
          Real tmp = n2[a];
          n2[a] = n3[a];
          n3[a] = tmp;
          tmp = c2[a];
          c2[a] = c3[a];
          c3[a] = tmp;
          tmp = q2[a];
          q2[a] = q3[a];
          q3[a] = tmp;
        }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      Real e[3], d = 0;
      e[0] = q1[0] - q2[0];
      e[1] = q1[1] - q2[1];
      e[2] = q1[2] - q2[2];
      d += det3(e, f12, v);
      e[0] = q2[0] - q3[0];
      e[1] = q2[1] - q3[1];
      e[2] = q2[2] - q3[2];
      d += det3(e, f23, v);
      e[0] = q3[0] - q1[0];
      e[1] = q3[1] - q1[1];
      e[2] = q3[2] - q1[2];
      d += det3(e, f31, v);
      vol += d;
    }
    return vol * (Real(1) / Real(6));
  }

  /// Per-facet areas by the same vertex-local scatter (area[k] zeroed by caller, size np). Each
  /// vertex scatters into its 3 incident facets; |n_i| is the only sqrt (per facet).
  /// Order/adjacency-free.
  KOKKOS_INLINE_FUNCTION void facetAreasPerVertex(Real* area) const {
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      int k1 = t0[t], k2 = t1[t], k3 = t2[t];
      Real n1[3], n2[3], n3[3];
      planeN(k1, n1);
      planeN(k2, n2);
      planeN(k3, n3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      Real D = dot3(n1, c1);
      if (D < Real(0)) {  // canonical: swap planes 2,3 (normals, cross, AND indices)
        for (int a = 0; a < 3; ++a) {
          Real tm = n2[a];
          n2[a] = n3[a];
          n3[a] = tm;
          tm = c2[a];
          c2[a] = c3[a];
          c3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      Real g[3];
      g[0] = f12[0] - f31[0];
      g[1] = f12[1] - f31[1];
      g[2] = f12[2] - f31[2];
      area[k1] += det3(n1, g, v) / (Real(2) * Kokkos::sqrt(dot3(n1, n1)));
      g[0] = f23[0] - f12[0];
      g[1] = f23[1] - f12[1];
      g[2] = f23[2] - f12[2];
      area[k2] += det3(n2, g, v) / (Real(2) * Kokkos::sqrt(dot3(n2, n2)));
      g[0] = f31[0] - f23[0];
      g[1] = f31[1] - f23[1];
      g[2] = f31[2] - f23[2];
      area[k3] += det3(n3, g, v) / (Real(2) * Kokkos::sqrt(dot3(n3, n3)));
    }
  }

  /// Scatter one facet's area + first moment (∫x dA) at a vertex into the per-facet accumulators.
  /// Facet i's local boundary at v is the path f_first → v → f_last with apex q_i (the foot point,
  /// in the facet plane): two signed triangles (q_i,f_first,v) and (q_i,v,f_last), oriented by the
  /// outward normal n_i. |n_i| is the one sqrt (per facet).
  KOKKOS_INLINE_FUNCTION static void scatterFacetMoment(int ki, const Real ni[3], const Real qi[3],
                                                        const Real ff[3], const Real fl[3],
                                                        const Real v[3], Real* area, Real* mx,
                                                        Real* my, Real* mz) {
    const Real inv2n = Real(0.5) / Kokkos::sqrt(dot3(ni, ni));
    const Real sa = det3(ni, ff, v) * inv2n;   // triangle (ni, ff, v)
    const Real sb = -det3(ni, fl, v) * inv2n;  // triangle (ni, v, fl)
    area[ki] += sa + sb;
    mx[ki] += sa * (qi[0] + ff[0] + v[0]) / Real(3) + sb * (qi[0] + v[0] + fl[0]) / Real(3);
    my[ki] += sa * (qi[1] + ff[1] + v[1]) / Real(3) + sb * (qi[1] + v[1] + fl[1]) / Real(3);
    mz[ki] += sa * (qi[2] + ff[2] + v[2]) / Real(3) + sb * (qi[2] + v[2] + fl[2]) / Real(3);
  }

  /// Per-facet area + first moment ∫x dA by the same vertex-local scatter (caller zeroes the
  /// np-sized arrays). The area-weighted facet centroid is c_k = (mx,my,mz)[k]/area[k]; for a
  /// Voronoi cell the volume gradient (force) is then dV_k = ∂V/∂r_k = (area_k/|r_k|)(r_k − c_k)
  /// with connector r_k = 2·n[k] — sort/adjacency-free.
  KOKKOS_INLINE_FUNCTION void facetMomentsPerVertex(Real* area, Real* mx, Real* my,
                                                    Real* mz) const {
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      int k1 = t0[t], k2 = t1[t], k3 = t2[t];
      Real n1[3], n2[3], n3[3];
      planeN(k1, n1);
      planeN(k2, n2);
      planeN(k3, n3);
      Real q1[3], q2[3], q3[3];  // foot points (cone apexes, centroids)
      footPoint(k1, q1);
      footPoint(k2, q2);
      footPoint(k3, q3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      if (dot3(n1, c1) < Real(0)) {  // canonical: swap planes 2,3 (normals, cross, indices)
        for (int a = 0; a < 3; ++a) {
          Real tm = n2[a];
          n2[a] = n3[a];
          n3[a] = tm;
          tm = c2[a];
          c2[a] = c3[a];
          c3[a] = tm;
          tm = q2[a];
          q2[a] = q3[a];
          q3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      scatterFacetMoment(k1, n1, q1, f12, f31, v, area, mx, my, mz);
      scatterFacetMoment(k2, n2, q2, f23, f12, v, area, mx, my, mz);
      scatterFacetMoment(k3, n3, q3, f31, f23, v, area, mx, my, mz);
    }
  }

  /// Scatter one facet's contribution to the volume-gradient NUMERATOR 2·S_a·q_k − S_m AT a vertex,
  /// with NO sqrt and into just the 3 output arrays. The trick: q_k is the SAME foot point (= qi)
  /// at every vertex of facet k, so the per-vertex term 2·da·qi − mom already carries it; summed
  /// over the facet's vertices it is exactly 2·(Σda)·q_k − Σmom = 2·S_a·q_k − S_m. `da`, `mom` are
  /// RAW (no 1/(2|n|) factor); geomVolumeGrad's fold supplies the shared 1/(2·nn[k]) once per facet
  /// (also sqrt-free).
  KOKKOS_INLINE_FUNCTION static void scatterGradRaw(int ki, const Real ni[3], const Real qi[3],
                                                    const Real ff[3], const Real fl[3],
                                                    const Real v[3], Real* dgx, Real* dgy,
                                                    Real* dgz) {
    const Real sa = det3(ni, ff, v);   // raw signed area of triangle (ni, ff, v)
    const Real sb = -det3(ni, fl, v);  // raw signed area of triangle (ni, v, fl)
    const Real da = sa + sb;
    const Real momx = sa * (qi[0] + ff[0] + v[0]) / Real(3) + sb * (qi[0] + v[0] + fl[0]) / Real(3);
    const Real momy = sa * (qi[1] + ff[1] + v[1]) / Real(3) + sb * (qi[1] + v[1] + fl[1]) / Real(3);
    const Real momz = sa * (qi[2] + ff[2] + v[2]) / Real(3) + sb * (qi[2] + v[2] + fl[2]) / Real(3);
    dgx[ki] += Real(2) * da * qi[0] - momx;  // 2·da·n_k − mom  (numerator piece)
    dgy[ki] += Real(2) * da * qi[1] - momy;
    dgz[ki] += Real(2) * da * qi[2] - momz;
  }

  /// geomVolumeGrad tier (Phase 2): cell volume + the volume gradient dV/dn_k per plane, with NO
  /// area/ centroid arrays exposed, NO sqrt anywhere, and only the 3 output arrays touched (so it
  /// keeps the compact cell's GPU occupancy). The gradient is w.r.t. the FOOT POINT q_k = σ_k n_k
  /// (= n_k for σ = +1; what Policy::chain consumes): dV/dq_k = σ_k(A_k/|q_k|)(2q_k − x̄_k);
  /// scattering the raw numerator 2·S_a·q_k − S_m per vertex (S_a = 2|n_k|·A_k, S_m = 2|n_k|·m_k),
  /// the per-facet fold is dV/dq_k = (numerator)/(2·nn[k]) with the SIGNED nn = σ|n|². Caller
  /// zeroes the np-sized dgx/dgy/dgz (accumulate the numerator, then overwritten in place by the
  /// fold). Matches geometryPerVertex's closed form to round-off. Voronoi position force dV/dr_k =
  /// ½·(dgx,dgy,dgz)[k]; the policy layer (Phase 3) owns that chain.
  KOKKOS_INLINE_FUNCTION void geomVolumeGrad(Real& vol, Real* dgx, Real* dgy, Real* dgz) const {
    Real V = 0;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      int k1 = t0[t], k2 = t1[t], k3 = t2[t];
      Real n1[3], n2[3], n3[3];
      planeN(k1, n1);
      planeN(k2, n2);
      planeN(k3, n3);
      Real q1[3], q2[3], q3[3];  // foot points (cone apexes, centroids)
      footPoint(k1, q1);
      footPoint(k2, q2);
      footPoint(k3, q3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      if (dot3(n1, c1) < Real(0)) {  // canonical D>0: swap planes 2,3 (normals, cross, indices)
        for (int a = 0; a < 3; ++a) {
          Real tm = n2[a];
          n2[a] = n3[a];
          n3[a] = tm;
          tm = c2[a];
          c2[a] = c3[a];
          c3[a] = tm;
          tm = q2[a];
          q2[a] = q3[a];
          q3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      Real e[3];
      e[0] = q1[0] - q2[0];
      e[1] = q1[1] - q2[1];
      e[2] = q1[2] - q2[2];
      V += det3(e, f12, v);
      e[0] = q2[0] - q3[0];
      e[1] = q2[1] - q3[1];
      e[2] = q2[2] - q3[2];
      V += det3(e, f23, v);
      e[0] = q3[0] - q1[0];
      e[1] = q3[1] - q1[1];
      e[2] = q3[2] - q1[2];
      V += det3(e, f31, v);
      scatterGradRaw(k1, n1, q1, f12, f31, v, dgx, dgy, dgz);
      scatterGradRaw(k2, n2, q2, f23, f12, v, dgx, dgy, dgz);
      scatterGradRaw(k3, n3, q3, f31, f23, v, dgx, dgy, dgz);
    }
    for (int k = 0; k < np; ++k) {  // per-facet fold, sqrt-free: numerator/(2·nn)
      const Real inv = (nn[k] != Real(0)) ? Real(1) / (Real(2) * nn[k]) : Real(0);  // signed
      dgx[k] *= inv;
      dgy[k] *= inv;
      dgz[k] *= inv;
    }
    vol = V * (Real(1) / Real(6));
  }

  /// Scatter one facet's RAW area S_a (=Σdet3) and RAW first moment S_m (=Σdet3·centroid_tri) AT a
  /// vertex — scatterFacetMoment without the 1/(2|n|) factor (so NO sqrt). geomVolumeArea defers
  /// the shared 1/(2|n|) to its per-facet fold, where it cancels against |n| for the area-vector
  /// and the gradient.
  KOKKOS_INLINE_FUNCTION static void scatterAreaMomentRaw(int ki, const Real ni[3],
                                                          const Real qi[3], const Real ff[3],
                                                          const Real fl[3], const Real v[3],
                                                          Real* sa_acc, Real* smx, Real* smy,
                                                          Real* smz) {
    const Real sa = det3(ni, ff, v);   // raw signed area of triangle (ni, ff, v)
    const Real sb = -det3(ni, fl, v);  // raw signed area of triangle (ni, v, fl)
    sa_acc[ki] += sa + sb;
    smx[ki] += sa * (qi[0] + ff[0] + v[0]) / Real(3) + sb * (qi[0] + v[0] + fl[0]) / Real(3);
    smy[ki] += sa * (qi[1] + ff[1] + v[1]) / Real(3) + sb * (qi[1] + v[1] + fl[1]) / Real(3);
    smz[ki] += sa * (qi[2] + ff[2] + v[2]) / Real(3) + sb * (qi[2] + v[2] + fl[2]) / Real(3);
  }

  /// geomVolumeArea tier (Phase 2): cell volume + the outward area-VECTOR A_k·n_k/|n_k| AND the
  /// volume gradient dV/dq_k per plane (q_k the foot point, see geomVolumeGrad) — the full G2
  /// physics set. Like geomVolumeGrad it is fully SQRT-FREE: areaVec_k = S_a·n_k/(2·|nn[k]|) and
  /// dV/dq_k = (2·S_a·q_k − S_m)/(2·nn[k]) (signed nn) —
  /// with the raw S_a (=2|n_k|·A_k) and S_m (=2|n_k|·m_k) scattered per vertex. No extra scratch:
  /// during the scatter `avx` holds S_a and (dgx,dgy,dgz) hold S_m; the per-facet fold overwrites
  /// them in place (so the compact-cell stack stays at the 6 caller arrays). Caller zeroes all six.
  /// The facet centroid, if wanted, is c_k = S_m/S_a (also sqrt-free) — derivable but not exposed
  /// here. Matches facetGeometry's areaVec/dv to round-off.
  KOKKOS_INLINE_FUNCTION void geomVolumeArea(Real& vol, Real* avx, Real* avy, Real* avz, Real* dgx,
                                             Real* dgy, Real* dgz) const {
    Real V = 0;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      int k1 = t0[t], k2 = t1[t], k3 = t2[t];
      Real n1[3], n2[3], n3[3];
      planeN(k1, n1);
      planeN(k2, n2);
      planeN(k3, n3);
      Real q1[3], q2[3], q3[3];  // foot points (cone apexes, centroids)
      footPoint(k1, q1);
      footPoint(k2, q2);
      footPoint(k3, q3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      if (dot3(n1, c1) < Real(0)) {  // canonical D>0: swap planes 2,3 (normals, cross, indices)
        for (int a = 0; a < 3; ++a) {
          Real tm = n2[a];
          n2[a] = n3[a];
          n3[a] = tm;
          tm = c2[a];
          c2[a] = c3[a];
          c3[a] = tm;
          tm = q2[a];
          q2[a] = q3[a];
          q3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      Real e[3];
      e[0] = q1[0] - q2[0];
      e[1] = q1[1] - q2[1];
      e[2] = q1[2] - q2[2];
      V += det3(e, f12, v);
      e[0] = q2[0] - q3[0];
      e[1] = q2[1] - q3[1];
      e[2] = q2[2] - q3[2];
      V += det3(e, f23, v);
      e[0] = q3[0] - q1[0];
      e[1] = q3[1] - q1[1];
      e[2] = q3[2] - q1[2];
      V += det3(e, f31, v);
      scatterAreaMomentRaw(k1, n1, q1, f12, f31, v, avx, dgx, dgy,
                           dgz);  // avx <- S_a, (dgx,dgy,dgz) <- S_m
      scatterAreaMomentRaw(k2, n2, q2, f23, f12, v, avx, dgx, dgy, dgz);
      scatterAreaMomentRaw(k3, n3, q3, f31, f23, v, avx, dgx, dgy, dgz);
    }
    for (int k = 0; k < np; ++k) {  // per-facet fold, sqrt-free
      const Real inv = (nn[k] != Real(0)) ? Real(1) / (Real(2) * nn[k]) : Real(0);  // signed
      const Real inva = (nn[k] != Real(0)) ? Real(1) / (Real(2) * Kokkos::fabs(nn[k])) : Real(0);
      Real qk[3];
      footPoint(k, qk);
      const Real sa = avx[k];  // raw area S_a (accumulated here during the scatter)
      const Real smx = dgx[k], smy = dgy[k], smz = dgz[k];
      dgx[k] = (Real(2) * sa * qk[0] - smx) * inv;  // dV/dn_k
      dgy[k] = (Real(2) * sa * qk[1] - smy) * inv;
      dgz[k] = (Real(2) * sa * qk[2] - smz) * inv;
      avx[k] = sa * n[k][0] * inva;  // outward area-vector A_k·n_k/|n_k|
      avy[k] = sa * n[k][1] * inva;
      avz[k] = sa * n[k][2] * inva;
    }
    vol = V * (Real(1) / Real(6));
  }

  /// Adjoint of a cross-product edge direction: (∂(N[p]×N[q])/∂n_j)^T w. Used by the analytic
  /// geomVolumeAreaGrad.
  KOKKOS_INLINE_FUNCTION static void edgeCrossAdj(int j, int p, int q, const Real Nn[3][3],
                                                  const Real w[3], Real out[3]) {
    if (j == p) {
      xprod(Nn[q], w, out);
    } else if (j == q) {
      Real tm[3];
      xprod(Nn[p], w, tm);
      out[0] = -tm[0];
      out[1] = -tm[1];
      out[2] = -tm[2];
    } else {
      out[0] = out[1] = out[2] = Real(0);
    }
  }

  /// geomFull primitive: the per-dual-triangle ("subtetrahedron") area-Jacobian block — the
  /// building block of the FULL coupled dA_k/dn_l (the OT/power-diagram Hessian), with NO ordering
  /// and NO adjacency. ANALYTIC, no-recompute version: it reuses the CACHED vertex v and computes
  /// the per-triangle intermediates (edge directions, feet) once in Real, then forms the
  /// derivatives in closed form. The vertex derivative is the rank-1 ∂v/∂n_j = (c_j/D)(2n_j − v)^T
  /// (c_j the cofactor, D the determinant); the area numerator N_i=det3(n_i,g_i,v) is
  /// differentiated trilinearly (∂/∂n_i = g_i×v, ∂/∂g via the foot adjoints, ∂/∂v via the rank-1
  /// above), and the 1/(2|n_i|) factor adds the −δ_ij A_i n_i/nn_i term. Outputs: `pl[3]` = the
  /// (canonically ordered) plane indices; `contrib[3]` = the area contributions (Σ over triangles
  /// reproduces facetAreasPerVertex's area[k]); `grad[i][j][c]` = ∂contrib_i/∂n_{pl[j]}[c].
  /// Consumer gathers A_{pl[i]} += contrib[i], dA_{pl[i]}/dn_{pl[j]} += grad[i][j], in any order.
  KOKKOS_INLINE_FUNCTION void geomVolumeAreaGrad(int t, int pl[3], Real contrib[3],
                                                 Real grad[3][3][3]) const {
    // planes + canonical swap (matches facetAreasPerVertex), reusing the cached vertex — nothing
    // recomputed. Every loop is VOR_UNROLL'd so the small local arrays scalarize into registers on
    // GPU (no local-memory spill from runtime indices); on CPU the macro is empty.
    int kk[3] = {t0[t], t1[t], t2[t]};
    Real Nn[3][3];
    VOR_UNROLL for (int a = 0; a < 3; ++a) {
      Nn[a][0] = n[kk[a]][0];
      Nn[a][1] = n[kk[a]][1];
      Nn[a][2] = n[kk[a]][2];
    }
    {
      Real c01[3];
      xprod(Nn[1], Nn[2], c01);
      if (dot3(Nn[0], c01) < Real(0)) {
        VOR_UNROLL for (int d = 0; d < 3; ++d) {
          Real tm = Nn[1][d];
          Nn[1][d] = Nn[2][d];
          Nn[2][d] = tm;
        }
        int tk = kk[1];
        kk[1] = kk[2];
        kk[2] = tk;
      }
    }
    pl[0] = kk[0];
    pl[1] = kk[1];
    pl[2] = kk[2];
    const Real v[3] = {vx[t], vy[t], vz[t]};
    Real nn3[3], u[3][3];  // u[a] = 2 q_a − v (q the foot point; = n_a for σ = +1)
    VOR_UNROLL for (int a = 0; a < 3; ++a) {
      nn3[a] = dot3(Nn[a], Nn[a]);  // |n_a|² (= |nn|)
      Real qa[3];
      footPoint(kk[a], qa);
      VOR_UNROLL for (int d = 0; d < 3; ++d) u[a][d] = Real(2) * qa[d] - v[d];
    }
    // edge directions e[m] = N[eP]×N[eQ] for edges (0,1),(1,2),(2,0); cofactor of plane j is c_j =
    // e[(j+1)%3]
    const int eP[3] = {0, 1, 2}, eQ[3] = {1, 2, 0};
    Real e[3][3], ecc[3], es[3], F[3][3];
    VOR_UNROLL for (int m = 0; m < 3; ++m) {
      xprod(Nn[eP[m]], Nn[eQ[m]], e[m]);
      ecc[m] = dot3(e[m], e[m]);
      const Real evc = dot3(v, e[m]);
      es[m] = (ecc[m] > Real(0)) ? evc / ecc[m] : Real(0);
      VOR_UNROLL for (int d = 0; d < 3; ++d) F[m][d] =
          v[d] - es[m] * e[m][d];  // foot of v on edge line m
    }
    const Real D = dot3(Nn[0], e[1]);  // e[1] = N1×N2 = cofactor c_0;  D = det(n0,n1,n2) > 0
    Real g[3][3], den[3];
    VOR_UNROLL for (int i = 0; i < 3; ++i) {  // facet i: g_i = F[i] − F[(i+2)%3]
      const int mb = (i + 2) % 3;
      VOR_UNROLL for (int d = 0; d < 3; ++d) g[i][d] = F[i][d] - F[mb][d];
      const Real Ni = det3(Nn[i], g[i], v);
      den[i] = Real(2) * Kokkos::sqrt(nn3[i]);
      contrib[i] = (den[i] > Real(0)) ? Ni / den[i] : Real(0);
    }
    VOR_UNROLL for (int i = 0; i < 3; ++i) {
      Real wi[3];
      xprod(v, Nn[i], wi);  // w_i = v×n_i  (∂det3(n_i,·,v)/∂g)
      Real nixg[3];
      xprod(Nn[i], g[i], nixg);  // n_i×g_i      (∂det3(n_i,g_i,·)/∂v)
      const int mb = (i + 2) % 3;
      VOR_UNROLL for (int j = 0; j < 3; ++j) {
        const Real* cj = e[(j + 1) % 3];  // cofactor of plane j
        Real gN[3] = {0, 0, 0};
        if (i == j) {
          Real gxv[3];
          xprod(g[i], v, gxv);
          VOR_UNROLL for (int d = 0; d < 3; ++d) gN[d] += gxv[d];
        }  // ∂/∂n_i
        const Real alpha = dot3(nixg, cj) / D;  // ∂/∂v (rank-1)
        VOR_UNROLL for (int d = 0; d < 3; ++d) gN[d] += alpha * u[j][d];
        // ∂/∂g = (∂F[i]/∂n_j − ∂F[(i+2)%3]/∂n_j)^T w_i  — the two foot adjoints
        VOR_UNROLL for (int s = 0; s < 2; ++s) {
          const int m = (s == 0) ? i : mb;
          const Real sgn = (s == 0) ? Real(1) : Real(-1);
          const int p = eP[m], q = eQ[m];
          const Real cjw = dot3(cj, wi);    // for vAdj
          const Real cje = dot3(cj, e[m]);  // for dS
          const Real emw = dot3(e[m], wi);
          Real eaW[3], eaV[3], eaE[3];
          edgeCrossAdj(j, p, q, Nn, wi, eaW);
          edgeCrossAdj(j, p, q, Nn, v, eaV);
          edgeCrossAdj(j, p, q, Nn, e[m], eaE);
          const Real inv_ecc = (ecc[m] > Real(0)) ? Real(1) / ecc[m] : Real(0);
          Real dS[3];  // ∂s_m/∂n_j
          VOR_UNROLL for (int d = 0; d < 3; ++d) dS[d] =
              ((cje / D) * u[j][d] + eaV[d]) * inv_ecc - (es[m] * inv_ecc) * Real(2) * eaE[d];
          // (∂F[m]/∂n_j)^T w_i = (c_j·w_i/D) u_j − (e_m·w_i) dS − s_m (∂e_m/∂n_j)^T w_i
          VOR_UNROLL for (int d = 0; d < 3; ++d) gN[d] +=
              sgn * ((cjw / D) * u[j][d] - emw * dS[d] - es[m] * eaW[d]);
        }
        const Real invden = (den[i] > Real(0)) ? Real(1) / den[i] : Real(0);
        VOR_UNROLL for (int d = 0; d < 3; ++d) grad[i][j][d] = gN[d] * invden;
        if (i == j) {  // 1/(2|n_i|) factor: −A_i n_i/nn_i
          const Real f = (nn3[i] > Real(0)) ? contrib[i] / nn3[i] : Real(0);
          VOR_UNROLL for (int d = 0; d < 3; ++d) grad[i][j][d] -= f * Nn[i][d];
        }
      }
    }
    // ∂/∂n_j → ∂/∂q_j (n_j = σ_j q_j): the outputs are derivatives w.r.t. the foot point.
    VOR_UNROLL for (int j = 0; j < 3; ++j) {
      const Real sg = sigmaOf(pl[j]);
      VOR_UNROLL for (int i = 0; i < 3; ++i) VOR_UNROLL for (int d = 0; d < 3; ++d) grad[i][j][d] *=
          sg;
    }
  }

  /// Reference (forward-AD) implementation of the per-triangle area-Jacobian, kept only as the
  /// machine-precision ORACLE for the analytic geomVolumeAreaGrad (it recomputes everything in dual
  /// arithmetic, including the vertex — the redundancy the analytic version removes). Same outputs
  /// as geomVolumeAreaGrad.
  KOKKOS_INLINE_FUNCTION void geomVolumeAreaGradAD(int t, int pl[3], Real contrib[3],
                                                   Real grad[3][3][3]) const {
    using D = detail::Dual<Real, 9>;
    int k1 = t0[t], k2 = t1[t], k3 = t2[t];
    Real rn1[3] = {n[k1][0], n[k1][1], n[k1][2]};
    Real rn2[3] = {n[k2][0], n[k2][1], n[k2][2]};
    Real rn3[3] = {n[k3][0], n[k3][1], n[k3][2]};
    {  // canonical D>0 swap on the real values (same as facetAreasPerVertex) so contributions land
       // right
      Real cc[3];
      xprod(rn2, rn3, cc);
      if (dot3(rn1, cc) < Real(0)) {
        for (int a = 0; a < 3; ++a) {
          Real tm = rn2[a];
          rn2[a] = rn3[a];
          rn3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
    }
    pl[0] = k1;
    pl[1] = k2;
    pl[2] = k3;
    D n1[3], n2[3], n3[3];
    for (int a = 0; a < 3; ++a) {  // seed: n1 <- slots 0..2, n2 <- 3..5, n3 <- 6..8
      n1[a] = detail::dseed<Real, 9>(rn1[a], a);
      n2[a] = detail::dseed<Real, 9>(rn2[a], 3 + a);
      n3[a] = detail::dseed<Real, 9>(rn3[a], 6 + a);
    }
    const D nn1 = detail::ddot<Real, 9>(n1, n1), nn2 = detail::ddot<Real, 9>(n2, n2),
            nn3 = detail::ddot<Real, 9>(n3, n3);
    D c1[3], c2[3], c3[3];
    detail::dcross<Real, 9>(n2, n3, c1);
    detail::dcross<Real, 9>(n3, n1, c2);
    detail::dcross<Real, 9>(n1, n2, c3);
    const D Dd = detail::ddot<Real, 9>(n1, c1);  // det
    // signed offsets σ|n|² in the vertex solve ONLY; the area denominators keep |n| = sqrt(n·n)
    const D s1 = detail::dnum<Real, 9>(sigmaOf(k1)), s2 = detail::dnum<Real, 9>(sigmaOf(k2)),
            s3 = detail::dnum<Real, 9>(sigmaOf(k3));
    D v[3];
    for (int a = 0; a < 3; ++a)
      v[a] = (s1 * nn1 * c1[a] + s2 * nn2 * c2[a] + s3 * nn3 * c3[a]) / Dd;  // Cramer: n·v = σ|n|²
    D f12[3], f23[3], f31[3];
    detail::dedgeFoot<Real, 9>(v, c3, f12);
    detail::dedgeFoot<Real, 9>(v, c1, f23);
    detail::dedgeFoot<Real, 9>(v, c2, f31);
    const D two = detail::dnum<Real, 9>(Real(2));
    D g[3], aa[3];
    for (int a = 0; a < 3; ++a)
      g[a] = f12[a] - f31[a];
    aa[0] = detail::ddet3<Real, 9>(n1, g, v) / (two * detail::dsqrt<Real, 9>(nn1));
    for (int a = 0; a < 3; ++a)
      g[a] = f23[a] - f12[a];
    aa[1] = detail::ddet3<Real, 9>(n2, g, v) / (two * detail::dsqrt<Real, 9>(nn2));
    for (int a = 0; a < 3; ++a)
      g[a] = f31[a] - f23[a];
    aa[2] = detail::ddet3<Real, 9>(n3, g, v) / (two * detail::dsqrt<Real, 9>(nn3));
    for (int i = 0; i < 3; ++i) {
      contrib[i] = aa[i].v;
      for (int j = 0; j < 3; ++j)
        for (int c = 0; c < 3; ++c)
          grad[i][j][c] = aa[i].d[3 * j + c] * sigmaOf(pl[j]);  // ∂/∂q_j
    }
  }

  /// MERGED vertex-local geometry: cell volume + per-facet area + per-facet first moment ∫x dA, all
  /// in ONE pass (shares n,c,D,v,feet per vertex). The production G1+G2 kernel — sort-free,
  /// adjacency-free. Caller zeroes the np-sized arrays. The area vector area[k]·n[k]/|n[k]| is
  /// outward (along the generator connector r) for every cell. For a Voronoi cell, with connector
  /// r_k = 2·n[k] (so |r_k| = 2·sqrt(nn[k])), derive per facet k:
  ///   areaVec_k = area[k] · r_k/|r_k| = area[k] · n[k]/|n[k]|   (outward, toward the neighbour)
  ///   centroid_k = (mx,my,mz)[k]/area[k]
  ///   force dV_k = (area[k]/|r_k|)·(r_k − centroid_k)
  KOKKOS_INLINE_FUNCTION void geometryPerVertex(Real& vol, Real* area, Real* mx, Real* my,
                                                Real* mz) const {
    Real V = 0;
    for (int t = 0; t < nt; ++t) {
      if (!alive[t])
        continue;
      int k1 = t0[t], k2 = t1[t], k3 = t2[t];
      Real n1[3], n2[3], n3[3];
      planeN(k1, n1);
      planeN(k2, n2);
      planeN(k3, n3);
      Real q1[3], q2[3], q3[3];  // foot points (cone apexes, centroids)
      footPoint(k1, q1);
      footPoint(k2, q2);
      footPoint(k3, q3);
      Real c1[3], c2[3], c3[3];
      xprod(n2, n3, c1);
      xprod(n3, n1, c2);
      xprod(n1, n2, c3);
      if (dot3(n1, c1) < Real(0)) {  // canonical D>0: swap planes 2,3 (normals, cross, indices)
        for (int a = 0; a < 3; ++a) {
          Real tm = n2[a];
          n2[a] = n3[a];
          n3[a] = tm;
          tm = c2[a];
          c2[a] = c3[a];
          c3[a] = tm;
          tm = q2[a];
          q2[a] = q3[a];
          q3[a] = tm;
        }
        int tk = k2;
        k2 = k3;
        k3 = tk;
      }
      const Real v[3] = {vx[t], vy[t], vz[t]};
      Real f12[3], f23[3], f31[3];
      edgeFoot(v, c3, f12);
      edgeFoot(v, c1, f23);
      edgeFoot(v, c2, f31);
      Real e[3];
      e[0] = q1[0] - q2[0];
      e[1] = q1[1] - q2[1];
      e[2] = q1[2] - q2[2];
      V += det3(e, f12, v);
      e[0] = q2[0] - q3[0];
      e[1] = q2[1] - q3[1];
      e[2] = q2[2] - q3[2];
      V += det3(e, f23, v);
      e[0] = q3[0] - q1[0];
      e[1] = q3[1] - q1[1];
      e[2] = q3[2] - q1[2];
      V += det3(e, f31, v);
      scatterFacetMoment(k1, n1, q1, f12, f31, v, area, mx, my, mz);
      scatterFacetMoment(k2, n2, q2, f23, f12, v, area, mx, my, mz);
      scatterFacetMoment(k3, n3, q3, f31, f23, v, area, mx, my, mz);
    }
    vol = V * (Real(1) / Real(6));
  }

  /// Per-facet physics geometry (G2 tier) for plane k of a VORONOI cell: the outward face area
  /// VECTOR, the volume gradient dV = ∂V/∂r_k, and the connecting vector r_k = 2·n[k] (the
  /// bisector's foot point is exactly half the neighbour's relative position). Matches the
  /// half-edge facetArea / facetConnect / facetConnVec. Returns false if k is not a face.
  /// VORONOI ONLY. A POWER cell's connector is not 2·n[k] (its plane is shifted by the weight
  /// difference, and the seed may lie outside its own cell): call facetGeometryFrom with the
  /// generator connector instead.
  KOKKOS_INLINE_FUNCTION bool facetGeometry(int k, Real areaVec[3], Real dv[3],
                                            Real conn[3]) const {
    const Real r[3] = {Real(2) * n[k][0], Real(2) * n[k][1],
                       Real(2) * n[k][2]};  // connector r = 2·foot
    if (!facetGeometryFrom(k, r, areaVec, dv))
      return false;
    conn[0] = r[0];
    conn[1] = r[1];
    conn[2] = r[2];
    return true;
  }

  /// Per-facet physics geometry for plane k given its generator connector r = p_j − p_i (the
  /// neighbour's min-image relative position the plane was built from): the face area VECTOR
  /// oriented along r (out of the cell, toward the neighbour) and dV = ∂V/∂r. Valid for both
  /// plane policies; returns false if k is not a face.
  ///
  /// Derivation of dV: the cell is { r·x ≤ ½(|r|² + c) } with c = w_i − w_j (0 for Voronoi).
  /// Perturbing r → r+δ at fixed weights moves a point x on face k off the plane by δ·(x−r); the
  /// outward normal displacement is −δ·(x−r)/|r|, so δV = ∫_face (−δ·(x−r)/|r|) dA =
  /// (area/|r|) δ·(r − c_k), with c_k the face centroid. Holding all other planes fixed, this is
  /// first-order exact ⇒
  ///   dV = ∂V/∂r = (area/|r|)·(r − c_k).
  KOKKOS_INLINE_FUNCTION bool facetGeometryFrom(int k, const Real r[3], Real areaVec[3],
                                                Real dv[3]) const {
    Real fx[MAXFV], fy[MAXFV], fz[MAXFV];
    const int m = faceOrdered(k, fx, fy, fz);
    if (m < 3)
      return false;
    Real A[3];
    polyAreaVec(fx, fy, fz, m, A);
    if (A[0] * r[0] + A[1] * r[1] + A[2] * r[2] < Real(0)) {  // orient outward (toward neighbour)
      A[0] = -A[0];
      A[1] = -A[1];
      A[2] = -A[2];
    }
    const Real area = Kokkos::sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2]);
    // area-weighted centroid (fan-triangulate from v0)
    Real cx = 0, cy = 0, cz = 0, asum = 0;
    for (int i = 1; i + 1 < m; ++i) {
      const Real ux = fx[i] - fx[0], uy = fy[i] - fy[0], uz = fz[i] - fz[0];
      const Real wx = fx[i + 1] - fx[0], wy = fy[i + 1] - fy[0], wz = fz[i + 1] - fz[0];
      const Real tx = uy * wz - uz * wy, ty = uz * wx - ux * wz, tz = ux * wy - uy * wx;
      const Real at = Real(0.5) * Kokkos::sqrt(tx * tx + ty * ty + tz * tz);
      cx += at * (fx[0] + fx[i] + fx[i + 1]);
      cy += at * (fy[0] + fy[i] + fy[i + 1]);
      cz += at * (fz[0] + fz[i] + fz[i + 1]);
      asum += at;
    }
    const Real inv = asum > Real(0) ? Real(1) / (Real(3) * asum) : Real(0);
    cx *= inv;
    cy *= inv;
    cz *= inv;
    const Real s = area / Kokkos::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    areaVec[0] = A[0];
    areaVec[1] = A[1];
    areaVec[2] = A[2];
    dv[0] = s * (r[0] - cx);
    dv[1] = s * (r[1] - cy);
    dv[2] = s * (r[2] - cz);
    return true;
  }
};

/// Build a cell from neighbour relative positions sorted by ascending distance (rSqHalf).
/// Policy = Voronoi (default) clips closest-first with the security-radius early-out: once the next
/// candidate's plane offset exceeds 2·max-vertex-rsq, no farther seed can cut. Policy = Power uses
/// the radical-plane offset ½(|r|²+w_self−w_nbr) and — in this reference builder — applies EVERY
/// candidate (no early-out; the bisector security certificate is invalid once the offset can go
/// negative, so P1 keeps the trivially-correct apply-all path). `weights` is indexed like `ids`
/// (neighbour weights); it may be null for Voronoi. Mirrors the half-edge buildVoronoiCell.
template <class Real, int MAXP, int MAXT, bool TrackAdj, class Policy = Voronoi>
KOKKOS_INLINE_FUNCTION void buildConvexCell(ConvexCell<Real, MAXP, MAXT, TrackAdj>& c,
                                            const Real L[3], const Real* relx, const Real* rely,
                                            const Real* relz, const int* ids, int nNbr,
                                            Real wSelf = Real(0), const Real* weights = nullptr) {
  c.initBox(L[0], L[1], L[2]);
  for (int i = 0; i < nNbr; ++i) {
    const Real n[3] = {relx[i], rely[i], relz[i]};
    Real wNbr = Real(0);
    if constexpr (Policy::kHasWeightDof)
      wNbr = weights[i];
    const Real off = Policy::template offsetFromRel<Real>(n, wSelf, wNbr);
    if constexpr (!Policy::kHasWeightDof) {
      if (!(off < Real(2) * c.maxVertexRsq()))
        break;  // security radius (bisector certificate; Voronoi only)
    }
    c.clip(n, off, ids[i]);
    if (c.overflow)
      return;
  }
}

}  // namespace peclet::voro

#endif  // PECLET_VORO_CONVEX_CELL_HPP
