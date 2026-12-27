/**
 * @file device/tessellator.hpp
 * \brief Full-system Voronoi/Power tessellation on device (migration Phase 3 + 7).
 *
 * Drives the Phase-2 cutter over every seed in a single device pass and writes
 * the result straight into the published CSR (TessellationView):
 *   1. cell-linked grid built by counting sort (parallel_scan offsets);
 *   2. per-seed build — gather the seeds in the surrounding (2·SW+1)³ grid block
 *      (periodic, minimal-image), then clip the cuboid closest-first. For the
 *      unweighted case a per-cell selection of the nearest unprocessed candidate
 *      stops as soon as it is beyond the security radius (2·rSqMax), so only the
 *      handful that can cut are touched (Phase-7 speedup, ~3× over cutting the
 *      whole block); Power applies every candidate (no security early-out). The
 *      cut is idempotent, so duplicate/periodic images are harmless;
 *   3. exclusive scan of per-cell facet counts -> CSR offsets;
 *   4. compaction of the per-cell facet records into the packed CSR.
 *
 * Each cell carries a security check: with grid cell size h and block half-width
 * SW the gathered region inscribes a sphere of radius SW·h, so the cell is
 * provably complete iff (SW·h)² > 4·rSqMax (the legacy rSqMin>4·rSq criterion).
 * Cells that fail it (or overflow the 128 cap) are flagged in the status array
 * for a host/large-scratch fallback — the plan's overflow path.
 *
 * Core header: Kokkos + core + the cutter, no physics.
 */
#ifndef PECLET_VORO_TESSELLATOR_HPP
#define PECLET_VORO_TESSELLATOR_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <Kokkos_Core.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "morton/morton.hpp"  // suite spatial-index primitive (after Kokkos_Core: MORTON_HD->KOKKOS_FUNCTION)
#include "peclet/core/common/view.hpp"
#include "peclet/voro/convex_cell.hpp"
#include "peclet/voro/sdf.hpp"
#include "peclet/voro/tess_grid.hpp"  // counting-sort grid + worklist (kWlOffBias, morton3, TessGrid)
#include "peclet/voro/tessellation_view.hpp"

namespace peclet::voro {

/// Per-cell status bits written by the build pass.
enum StatusBit {
  kOk = 0,
  kOverflow = 1,
  kEmpty = 2,  // zero-volume cell: an SDF seed in the solid, or an empty power cell (kBuried)
  kIncomplete = 4,
  // Power only, informational (NOT a defect): the seed lies outside its own NON-empty cell (some
  // facet plane has radical offset d = ½(|r|²+w_i−w_j) < 0, stored sign-safe with nn < 0). The
  // geometry is exact.
  kNegOffset = 8,
  // kBuried — Power only, exact (NOT a defect): the power cell is EMPTY (every point is dominated
  // in power distance); published with zero volume and no facets, always together with kEmpty.
  // Rung A2a validity diagnostic kReachExceeded: the cell's converged search reach exceeded half
  // the smallest box edge, so the min-image gather may have missed a non-nearest periodic image
  // and the partition is not guaranteed exact.
  kBuried = 16,
  kReachExceeded = 32,
  // Informational, NOT a defect: a cut of this cell met (near-)cospherical input — a vertex ON the
  // cutting plane to round-off — and the clip's topology rule decided it (ConvexCell::degenerate,
  // see inconsistentFan / growDisk). The cell is a valid convex cell, exact up to round-off.
  kDegenerate = 64,
  // The finished cell (after the SDF clip) reaches beyond the seeds that were examined: a neighbour
  // may be missing. Always together with kIncomplete, which judges the cell before the SDF clip: a
  // cell next to a wall may extend far into the solid, where a missing seed does not matter.
  kUncovered = 128
};

/// The cells of a build that are not certified.
struct UncertifiedCells {
  long reachExceeded = 0;  ///< a search reach beyond half the box (kReachExceeded)
  long uncovered = 0;      ///< a neighbour may be missing (kUncovered)
  long overflow = 0;       ///< a capacity was reached (kOverflow)
  bool any() const { return reachExceeded > 0 || uncovered > 0 || overflow > 0; }
};

/// Number of cells of `status[0..n)` with one of the bits `bits`.
inline long countStatus(const Kokkos::View<int*, peclet::core::MemSpace>& status, int n, int bits) {
  long count = 0;
  Kokkos::parallel_reduce(
      "tess.countStatus", Kokkos::RangePolicy<peclet::core::ExecSpace>(0, n),
      KOKKOS_LAMBDA(const int i, long& a) { a += (status(i) & bits) ? 1 : 0; }, count);
  return count;
}

inline UncertifiedCells countUncertified(const Kokkos::View<int*, peclet::core::MemSpace>& status,
                                         int n) {
  UncertifiedCells u;
  if (countStatus(status, n, kReachExceeded | kUncovered | kOverflow) > 0) {
    u.reachExceeded = countStatus(status, n, kReachExceeded);
    u.uncovered = countStatus(status, n, kUncovered);
    u.overflow = countStatus(status, n, kOverflow);
  }
  return u;
}

template <class Real>
struct TessellatorResult {
  TessellationView<Real> view;
  Kokkos::View<int*, peclet::core::MemSpace> status;  // per-cell StatusBit mask
  /// Times the facet / edge over-buffer estimate was exceeded and the build pass re-run at the
  /// exact demand (0 normally; at most 2). A silent rebuild otherwise — surfaced so a caller
  /// sees the doubled build cost without a profiling flag (Tessellation.diagnostics.build_report).
  int overBufferRebuilds = 0;
};

/**
 * Per-cell build on the compact ConvexCell (dual-triangle) representation — one thread per
 * cell (RangePolicy; the cell lives in the per-thread register/local frame). Holds the
 * grid-sorted inputs, the published outputs, and the grid scalars; buildCell clips the
 * worklist neighbours on the fly and emits the per-facet CSR (neighbour id + area vector +
 * dV + connector) via ConvexCell::facetGeometry — the same quantities the retired half-edge
 * ScratchCell published, now from the leaner cell whose geometry is a cheap separate pass
 * (so re-eval over a fixed topology is possible: ConvexCell::reevalGeometry).
 */
/// Rung A3 — the facet-edge AREA-JACOBIAN CSR of one finalised cell (shared by the cold build's
/// CellBuilder::publishAreaGrad and reevalPublish). Per triangle, ConvexCell::geomVolumeAreaGrad
/// gives the 3x3 blocks ∂contrib_i/∂n_{pl[j]}; summed over the cell's triangles they are exactly
/// ∂A_{pl[i]}/∂n_{pl[j]}, and (i, j) with i != j is always an edge pair (the two planes meet at
/// that vertex), so the CSR is the union of {self} ∪ {edge partners} per face — enumerated from
/// the triangle list (dedup by a short scan; `part`/`pcnt` are the caller's MAXF*kMaxFV /
/// MAXF scratch), then filled by one scatter pass. Planes that publish no face (< 3 live
/// triangles) are skipped as partners: no area, and their sliver dependence is below the
/// published-face contract. `faces[0..nf)` = the cell's face planes in CSR order.
template <class Cell, int MAXF>
KOKKOS_INLINE_FUNCTION int areaGradEnumerate(const Cell& c, const int* faces, int nf,
                                             unsigned char* part, unsigned char* pcnt, bool& full) {
  constexpr int kMaxFV = Cell::MAXFV;
  signed char faceOf[256];
  for (int k = 0; k < c.np; ++k)
    faceOf[k] = -1;
  for (int idx = 0; idx < nf; ++idx)
    faceOf[faces[idx]] = (signed char)idx;
  for (int idx = 0; idx < nf; ++idx)
    pcnt[idx] = 0;
  full = false;
  for (int t = 0; t < c.nt; ++t) {
    if (!c.alive[t])
      continue;
    const int tp[3] = {c.t0[t], c.t1[t], c.t2[t]};
    for (int a = 0; a < 3; ++a) {
      const int fa = faceOf[tp[a]];
      if (fa < 0)
        continue;
      for (int b = 0; b < 3; ++b) {
        if (b == a)
          continue;
        const int fb = faceOf[tp[b]];
        if (fb < 0)
          continue;
        bool seen = false;
        for (int q = 0; q < pcnt[fa]; ++q)
          if (part[fa * kMaxFV + q] == (unsigned char)fb) {
            seen = true;
            break;
          }
        if (seen)
          continue;
        if (pcnt[fa] >= kMaxFV) {
          full = true;
          continue;
        }
        part[fa * kMaxFV + pcnt[fa]] = (unsigned char)fb;
        ++pcnt[fa];
      }
    }
  }
  int total = 0;
  for (int idx = 0; idx < nf; ++idx)
    total += 1 + pcnt[idx];
  return total;
}

/// Fill the CSR entries reserved at `ebase` (see areaGradEnumerate): offsets/counts per facet
/// (facet g = base + idx), partner facet indices (slot 0 = self), and the accumulated blocks.
template <class Cell, int MAXF, class IView, class RView>
KOKKOS_INLINE_FUNCTION void areaGradFill(const Cell& c, const int* faces, int nf,
                                         const unsigned char* part, const unsigned char* pcnt,
                                         int base, int ebase, const IView& oEdgeOff,
                                         const IView& oEdgeCnt, const IView& oEdgeFacet,
                                         const RView& oEdgeGrad, const RView& oEdgeLen) {
  using Real = typename RView::non_const_value_type;
  constexpr int kMaxFV = Cell::MAXFV;
  // Edge lengths (track C2a′, opt-in when oEdgeLen is sized): each facet-edge slot is visited by
  // exactly the two dual triangles (cell vertices) it joins; accumulate S = v1 + v2 and
  // Q = |v1|² + |v2|² in a 4-stride scratch, then |v1 − v2|² = 2Q − |S|² (no per-edge state).
  const bool wl = oEdgeLen.extent(0) > 0;
  signed char faceOf[256];
  for (int k = 0; k < c.np; ++k)
    faceOf[k] = -1;
  for (int idx = 0; idx < nf; ++idx)
    faceOf[faces[idx]] = (signed char)idx;
  int run = ebase;
  for (int idx = 0; idx < nf; ++idx) {
    oEdgeOff(base + idx) = run;
    oEdgeCnt(base + idx) = 1 + pcnt[idx];
    oEdgeFacet(run) = base + idx;
    for (int q = 0; q < pcnt[idx]; ++q)
      oEdgeFacet(run + 1 + q) = base + part[idx * kMaxFV + q];
    for (int e = 0; e < 1 + pcnt[idx]; ++e) {
      for (int cc = 0; cc < 3; ++cc)
        oEdgeGrad((size_t)(run + e) * 3 + cc) = Real(0);
      if (wl)
        for (int cc = 0; cc < 4; ++cc)
          oEdgeLen((size_t)(run + e) * 4 + cc) = Real(0);
    }
    run += 1 + pcnt[idx];
  }
  for (int t = 0; t < c.nt; ++t) {
    if (!c.alive[t])
      continue;
    int pl[3];
    Real contrib[3], grad[3][3][3];
    c.geomVolumeAreaGrad(t, pl, contrib, grad);
    for (int a = 0; a < 3; ++a) {
      const int fa = faceOf[pl[a]];
      if (fa < 0)
        continue;
      const int eoff = oEdgeOff(base + fa);
      for (int b = 0; b < 3; ++b) {
        const int fb = faceOf[pl[b]];
        if (fb < 0)
          continue;
        int slot = 0;
        if (b != a) {
          slot = -1;
          for (int q = 0; q < pcnt[fa]; ++q)
            if (part[fa * kMaxFV + q] == (unsigned char)fb) {
              slot = 1 + q;
              break;
            }
          if (slot < 0)
            continue;
        }
        const size_t o = (size_t)(eoff + slot) * 3;
        oEdgeGrad(o + 0) += grad[a][b][0];
        oEdgeGrad(o + 1) += grad[a][b][1];
        oEdgeGrad(o + 2) += grad[a][b][2];
        if (wl && slot > 0) {
          const size_t l = (size_t)(eoff + slot) * 4;
          oEdgeLen(l + 0) += c.vx[t];
          oEdgeLen(l + 1) += c.vy[t];
          oEdgeLen(l + 2) += c.vz[t];
          oEdgeLen(l + 3) += c.vx[t] * c.vx[t] + c.vy[t] * c.vy[t] + c.vz[t] * c.vz[t];
        }
      }
    }
  }
  if (wl) {  // finalize: slot 0 (the facet itself) = 0, partners = |v1 − v2|
    for (int e = ebase; e < run; ++e) {
      const size_t l = (size_t)e * 4;
      const Real S2 = oEdgeLen(l) * oEdgeLen(l) + oEdgeLen(l + 1) * oEdgeLen(l + 1) +
                      oEdgeLen(l + 2) * oEdgeLen(l + 2);
      const Real d2 = Real(2) * oEdgeLen(l + 3) - S2;
      oEdgeLen(l) = d2 > Real(0) ? Kokkos::sqrt(d2) : Real(0);
    }
  }
}

template <class Real, bool Weighted, class Sdf, bool TrackAdj = false, int MAXP = kMaxPlanes,
          int MAXT = kMaxTriangles>
struct CellBuilder {
  using MemSpace = peclet::core::MemSpace;
  // Cell capacities: 64 planes / 112 dual triangles is the production layout (the topology
  // store's strides). A static build may ask for more (wall-adapted seed shells around curved
  // walls need ~100 planes per wall cell — rung C4/B follow-up): buildTessellation<…, MAXP, MAXT>.
  static constexpr int kMaxP = MAXP;     // plane cap (overflow -> kOverflow)
  static constexpr int kMaxT = MAXT;     // dual-triangle (vertex) cap
  static constexpr int MAXF_TMP = MAXP;  // max facets one cell may publish
  using Cell = ConvexCell<Real, kMaxP, kMaxT, TrackAdj>;
  using PlanePolicy = std::conditional_t<Weighted, Power, Voronoi>;  // radical vs bisector planes

  // Grid-sorted inputs (read).
  Kokkos::View<int*, MemSpace> binned;
  Kokkos::View<Real*, MemSpace> posSorted;
  Kokkos::View<Real*, MemSpace> wSorted;
  Kokkos::View<gid_t*, MemSpace> gidSorted;
  Kokkos::View<int*, MemSpace> cellStart;
  // Per-sub-position worklist (both backends): for the wlS^3 sub-region a seed lands in, the
  // block offsets (packed (dx,dy,dz), kWlOffBias) sorted by nearest-corner dist^2 (wlRmin,
  // absolute). The Voronoi gather walks the presorted list and breaks once wlRmin exceeds the
  // security radius — a table lookup, no per-block geometry. ConvexCell is lean enough that
  // the worklist runs on the GPU too (its geometry pass is cheap, so no occupancy penalty).
  Kokkos::View<int*, MemSpace> wlOff;
  Kokkos::View<Real*, MemSpace> wlRmin;
  // Published outputs (write).
  Kokkos::View<int*, MemSpace> status;
  Kokkos::View<Real*, MemSpace> cellVol;
  Kokkos::View<int*, MemSpace> facetCount;
  Kokkos::View<int*, MemSpace> cellFacetBase;
  Kokkos::View<int*, MemSpace> oNbr;
  Kokkos::View<Real*, MemSpace> oArea, oDV, oConn;
  Kokkos::View<int*, MemSpace> facetCursor;
  // Grid scalars.
  Real icx, icy, icz, Lx, Ly, Lz;
  Real coverage;  // TessGrid::coverage
  Real wMaxAll;   // global max weight (Power only) — bounds the weight-aware worklist reach
  int dimx, dimy, dimz, nOff, wlS;
  bool useMorton, haveGid, withForceGeom;
  size_t facetCap;
  Sdf sdf;
  // Optional Part-II (moving-points) outputs — emitted only when the views are sized (else left
  // empty so existing callers are unaffected): the compact resident TOPOLOGY store (np/nt +
  // pnbr/packed-triangles at kMaxP/kMaxT strides, written from the final clipped cell) and the
  // per-cell CANDIDATE (skin) list = the neighbour ids this cell examined (within the worklist's
  // security reach), capped at candCap. Together they let a later step re-evaluate geometry
  // (ConvexCell::reevalGeometry) and locally repair off the skin list without re-gathering. See
  // peclet/voro/docs/voronoi_dynamic_update_study.md.
  Kokkos::View<int*, MemSpace> oNp, oNt, oTopoPnbr;
  Kokkos::View<unsigned*, MemSpace> oTri;
  Kokkos::View<unsigned char*, MemSpace>
      oPoke4;  // N*kMaxT*4 local-cert plane set (3 edge-opposite +
               // 4th-face), emitted only when TrackAdj && emitTopo
  Kokkos::View<int*, MemSpace> oCand, oCandCnt;
  bool emitTopo, emitCand;
  int candCap;
  // Optional (rung A0): the resident SDF WALL planes of each finalised cell, persisted alongside
  // the topology so the moving-point path can re-evaluate a wall-clipped cell (a wall plane has no
  // partner seed to rebuild it from). No-op when the store is unallocated.
  WallStore<Real> oWall;
  // Optional (rung A3): the facet-edge AREA-JACOBIAN CSR (TessellationView::edge*). Written only
  // when `withAreaGrad` (the views are sized); one atomic reservation per cell on `edgeCursor`.
  static constexpr int kMaxFV = Cell::MAXFV;  // edge partners one face may have
  Kokkos::View<int*, MemSpace> oEdgeOff, oEdgeCnt, oEdgeFacet;
  Kokkos::View<Real*, MemSpace> oEdgeGrad;
  Kokkos::View<Real*, MemSpace> oEdgeLen;  // 4-stride scratch → edge lengths (C2a′)
  Kokkos::View<int*, MemSpace> edgeCursor;
  size_t edgeCap = 0;
  bool withAreaGrad = false;
  // Optional (moving-point certificate completeness): per-cell NEAR-MISS list — the examined
  // candidates whose plane did NOT cut but came within `nearMargin` of a vertex, plus the search
  // reach extended by the margin so no such candidate hides just beyond the security radius. The
  // repair's certificate re-tests these planes each step (ConvexCell::planeGap), which closes
  // the face-gain blind spot of the seed-local certificate. A count of nearCap+1 marks overflow
  // (the cell is then re-gathered every step). Emitted only when oNear is sized.
  Kokkos::View<int*, MemSpace> oNear, oNearCnt;
  int nearCap = 0;
  Real nearMargin = Real(0);
  // Optional (rung A1, force half): per-cell wall part of dV/dx and dA_wall/dx by in-kernel
  // central differences of the SDF clip (sdfWallFD). Emitted only when oWallDV is sized.
  Kokkos::View<Real*, MemSpace> oWallDV, oWallDA;
  // Optional (track B, rung B1): per-facet second moment ∫|s|² dA about the foot point (over-buffer
  // like oArea; packed with the facet CSR). Emitted only when oMoment2 is sized.
  Kokkos::View<Real*, MemSpace> oMoment2;
  // Original seed index -> grid-sorted slot (TessGrid::slotOf). Read only by a Power build's
  // publish: a radical plane's connector is the generator connector relVec(slotOf(pnbr)), not
  // 2·foot. Unused (may be empty) for Voronoi.
  Kokkos::View<int*, MemSpace> slotOf;
  int nOffFirst = 0;  // TessGrid::nOffFirst

  /// Rung A3: publish the per-facet area Jacobians of finalised cell `c` (facets `faces[0..nf)`
  /// at CSR base `base`) into the facet-edge CSR: one atomic reservation on `edgeCursor`, then
  /// the shared areaGradEnumerate / areaGradFill (also used by reevalPublish on the resident
  /// store, where the reservation is a prefix sum instead).
  KOKKOS_INLINE_FUNCTION void publishAreaGrad(const Cell& c, int i, int base, const int* faces,
                                              int nf) const {
    unsigned char part[MAXF_TMP * kMaxFV];
    unsigned char pcnt[MAXF_TMP];
    bool full = false;
    const int total = areaGradEnumerate<Cell, MAXF_TMP>(c, faces, nf, part, pcnt, full);
    const int ebase = Kokkos::atomic_fetch_add(&edgeCursor(0), total);
    if (full || (size_t)ebase + (size_t)total > edgeCap) {
      status(i) |= kOverflow;
      for (int idx = 0; idx < nf; ++idx) {
        oEdgeOff(base + idx) = 0;
        oEdgeCnt(base + idx) = 0;
      }
      return;
    }
    areaGradFill<Cell, MAXF_TMP>(c, faces, nf, part, pcnt, base, ebase, oEdgeOff, oEdgeCnt,
                                 oEdgeFacet, oEdgeGrad, oEdgeLen);
  }

  /// Minimal-image relative vector from the seed at (pix,piy,piz) to sorted seed q.
  KOKKOS_INLINE_FUNCTION void relVec(int q, Real pix, Real piy, Real piz, Real pv[3]) const {
    Real rx = posSorted(3 * q + 0) - pix, ry = posSorted(3 * q + 1) - piy,
         rz = posSorted(3 * q + 2) - piz;
    const Real Lxh = Real(0.5) * Lx, Lyh = Real(0.5) * Ly, Lzh = Real(0.5) * Lz;
    pv[0] = rx > Lxh ? rx - Lx : (rx < -Lxh ? rx + Lx : rx);
    pv[1] = ry > Lyh ? ry - Ly : (ry < -Lyh ? ry + Ly : ry);
    pv[2] = rz > Lzh ? rz - Lz : (rz < -Lzh ? rz + Lz : rz);
  }

  /// Linear/Morton index of the grid cell at raw (periodic-unwrapped) offset.
  KOKKOS_INLINE_FUNCTION int gridCell(int rgx, int rgy, int rgz) const {
    int gx = rgx < 0 ? rgx + dimx : (rgx >= dimx ? rgx - dimx : rgx);
    int gy = rgy < 0 ? rgy + dimy : (rgy >= dimy ? rgy - dimy : rgy);
    int gz = rgz < 0 ? rgz + dimz : (rgz >= dimz ? rgz - dimz : rgz);
    return useMorton ? morton3(gx, gy, gz) : (gx + gy * dimx + gz * dimx * dimy);
  }

  /// Home grid cell index (cx,cy,cz) of seed (pix,piy,piz).
  KOKKOS_INLINE_FUNCTION void homeCell(Real pix, Real piy, Real piz, int& cx, int& cy,
                                       int& cz) const {
    cx = ((((int)Kokkos::floor(pix * icx)) % dimx) + dimx) % dimx;
    cy = ((((int)Kokkos::floor(piy * icy)) % dimy) + dimy) % dimy;
    cz = ((((int)Kokkos::floor(piz * icz)) % dimz) + dimz) % dimz;
  }

  /// Flat base offset into the worklist tables for the wlS^3 sub-region the seed lands in.
  KOKKOS_INLINE_FUNCTION int subBase(Real pix, Real piy, Real piz) const {
    const Real fxi = pix * icx, fyi = piy * icy, fzi = piz * icz;
    int sx = (int)((fxi - Kokkos::floor(fxi)) * Real(wlS));
    int sy = (int)((fyi - Kokkos::floor(fyi)) * Real(wlS));
    int sz = (int)((fzi - Kokkos::floor(fzi)) * Real(wlS));
    sx = sx < 0 ? 0 : (sx >= wlS ? wlS - 1 : sx);
    sy = sy < 0 ? 0 : (sy >= wlS ? wlS - 1 : sy);
    sz = sz < 0 ? 0 : (sz >= wlS ? wlS - 1 : sz);
    return (sx + wlS * (sy + wlS * sz)) * nOff;
  }

  /// Decode worklist entry g (relative to base) into a grid-cell index.
  KOKKOS_INLINE_FUNCTION int worklistCell(int base, int g, int cx, int cy, int cz) const {
    const int packed = wlOff(base + g);
    const int rgx = cx + ((packed & 0xFF) - kWlOffBias);
    const int rgy = cy + (((packed >> 8) & 0xFF) - kWlOffBias);
    const int rgz = cz + (((packed >> 16) & 0xFF) - kWlOffBias);
    return gridCell(rgx, rgy, rgz);
  }

  /// Search with the window of `grid`, which is the grid of this builder with another worklist.
  void setWindow(const TessGrid<Real>& grid) {
    wlOff = grid.wlOff;
    wlRmin = grid.wlRmin;
    nOff = grid.nOff;
    nOffFirst = grid.nOffFirst;
    wlS = grid.wlS;
    coverage = grid.coverage;
  }

  /// Whether every seed that can cut `c` was examined. Voronoi: within 2·rmax; Power: within the
  /// larger weight-aware reach, which counts a heavy far neighbour.
  KOKKOS_INLINE_FUNCTION bool covered(const Cell& c, Real wSelf) const {
    return coverage * coverage >
           PlanePolicy::template blockReachSq<Real>(c.maxVertexRsq(), wSelf, wMaxAll);
  }

  /// Persist an EMPTY cell (seed in the solid / buried power cell) into the topology store: the six
  /// box planes and no triangles, so a later re-eval yields volume 0, a clean certificate and no
  /// faces — instead of the stale pre-emptying topology the store would otherwise keep.
  KOKKOS_INLINE_FUNCTION void emitEmptyTopo(int i) const {
    oNp(i) = 6;
    oNt(i) = 0;
    for (int k = 0; k < 6; ++k)  // the box slots too, so an empty cell's store is fully defined
      oTopoPnbr[(size_t)i * kMaxP + k] = -1;
    if (oWall.active())
      oWall.cnt(i) = 0;
  }

  /// Finish a built cell: completeness flag (judged on the un-clipped cell), optional SDF
  /// boundary clip, status/volume, and the per-facet CSR write (one atomic reservation into
  /// the over-buffer).
  KOKKOS_INLINE_FUNCTION void finishCell(Cell& c, int i, Real pix, Real piy, Real piz,
                                         Real wSelf = Real(0)) const {
    if (c.overflow) {
      status(i) = kOverflow;
      facetCount(i) = 0;
      cellFacetBase(i) = 0;
      cellVol(i) = Real(0);
      if (emitTopo)
        emitEmptyTopo(i);  // an overflowed cell reads as empty, never as its stale predecessor
      return;
    }
    const bool incomplete = !covered(c, wSelf);
    (void)sdf;
    if constexpr (!std::is_same_v<Sdf, NoSdf>) {
      const Real seedW[3] = {pix, piy, piz};
      const bool wallFD = oWallDV.extent(0) > 0;
      Real dV[3] = {Real(0), Real(0), Real(0)}, dA[3] = {Real(0), Real(0), Real(0)};
      if (wallFD) {
        // the un-clipped cell is only needed when the clip will act (seed within the circumradius)
        const Real phiC = sdf.eval(pix, piy, piz);
        const Real rad = Kokkos::sqrt(c.maxVertexRsq());
        if (phiC > Real(0) && phiC <= rad + Real(1e-8)) {
          Cell unclipped;
          unclipped.copyFrom(c);
          clipCellAgainstSdf<Real, kMaxP, kMaxT>(c, seedW, sdf);
          bool hasWall = false;
          for (int k = 0; k < c.np && !hasWall; ++k)
            hasWall = (c.pnbr[k] == kBoundaryFacet);
          if (hasWall && !c.empty() && !c.overflow)
            sdfWallFD<Real, kMaxP, kMaxT>(unclipped, seedW, sdf, Real(1e-4) * rad, dV, dA);
        } else {
          clipCellAgainstSdf<Real, kMaxP, kMaxT>(c, seedW, sdf);
        }
        for (int d = 0; d < 3; ++d) {
          oWallDV(3 * (size_t)i + d) = dV[d];
          oWallDA(3 * (size_t)i + d) = dA[d];
        }
      } else {
        clipCellAgainstSdf<Real, kMaxP, kMaxT>(c, seedW, sdf);
      }
    }
    int st = kOk;
    if (c.overflow)
      st |= kOverflow;
    if (c.degenerate)
      st |= kDegenerate;
    // A2a: the converged search reach must stay within the min-image half box.
    {
      const Real reachR =
          Kokkos::sqrt(PlanePolicy::template blockReachSq<Real>(c.maxVertexRsq(), wSelf, wMaxAll));
      Real Lmin = Lx < Ly ? Lx : Ly;
      Lmin = Lmin < Lz ? Lmin : Lz;
      if (reachR > Real(0.5) * Lmin)
        st |= kReachExceeded;
    }
    const bool empty = c.empty();
    if (empty)
      st |= kEmpty;
    if (incomplete)
      st |= covered(c, wSelf) ? kIncomplete : kIncomplete | kUncovered;
    if constexpr (Weighted) {
      // The seed lies outside its own non-empty cell iff some facet plane excludes it (nn < 0):
      // informational, the geometry is exact (independent of the gather order).
      if (!empty && !c.overflow) {
        bool neg = false;
        for (int t = 0; t < c.nt && !neg; ++t)
          if (c.alive[t])
            neg = c.nn[c.t0[t]] < Real(0) || c.nn[c.t1[t]] < Real(0) || c.nn[c.t2[t]] < Real(0);
        if (neg)
          st |= kNegOffset;
      }
    }
    cellVol(i) = (empty || c.overflow) ? Real(0) : c.volumePerVertex();

    // Part-II: persist the final (post-SDF-clip) topology so a later step can re-eval/repair
    // without a rebuild.
    if (emitTopo && !empty && !c.overflow) {
      oNp(i) = c.np;
      oNt(i) = c.nt;
      for (int k = 0; k < c.np; ++k)
        oTopoPnbr[(size_t)i * kMaxP + k] = c.pnbr[k];
      for (int t = 0; t < c.nt; ++t)
        oTri[(size_t)i * kMaxT + t] = (unsigned)c.t0[t] | ((unsigned)c.t1[t] << 8) |
                                      ((unsigned)c.t2[t] << 16) | ((c.alive[t] ? 1u : 0u) << 24);
      if constexpr (TrackAdj)  // derive the local-cert plane set from the clip-maintained adj (no
                               // findSharing)
        c.computePoke4(&oPoke4[(size_t)i * kMaxT * 4]);
      oWall.save(i, c);  // wall planes (no-op unless the store is allocated)
    } else if (emitTopo && empty) {
      emitEmptyTopo(i);
    }

    // Collect this cell's live faces (a plane with >=3 incident live triangles), then reserve
    // a contiguous CSR range with one atomic and write the per-facet geometry straight in.
    int faces[MAXF_TMP];
    int nf = 0;
    if (!empty && !c.overflow) {
      for (int k = 0; k < c.np; ++k) {
        int cnt = 0;
        for (int t = 0; t < c.nt; ++t)
          if (c.alive[t] && (c.t0[t] == k || c.t1[t] == k || c.t2[t] == k))
            ++cnt;
        if (cnt < 3)
          continue;  // not a polygon face
        if (nf >= MAXF_TMP) {
          st |= kOverflow;
          break;
        }
        faces[nf++] = k;
      }
    }
    status(i) = st;
    const int base = Kokkos::atomic_fetch_add(&facetCursor(0), nf);
    if ((size_t)base + (size_t)nf > facetCap) {
      status(i) |= kOverflow;
      facetCount(i) = 0;
      cellFacetBase(i) = 0;
      return;
    }
    facetCount(i) = nf;
    cellFacetBase(i) = base;
    if (withAreaGrad && nf > 0)
      publishAreaGrad(c, i, base, faces, nf);
    for (int idx = 0; idx < nf; ++idx) {
      const int k = faces[idx];
      Real area[3] = {0, 0, 0}, dv[3] = {0, 0, 0}, conn[3];
      conn[0] = Real(2) * c.n[k][0];
      conn[1] = Real(2) * c.n[k][1];
      conn[2] = Real(2) * c.n[k][2];
      if constexpr (Weighted) {
        // Power: the connector is the generator connector the radical plane was clipped with
        // (the same relVec), not 2·foot: the plane is shifted by the weight difference (and a
        // re-evaluated cell whose seed lies outside it has its foot pointing AWAY from the
        // neighbour, see reevalPublish). Box and wall planes (pnbr < 0) keep 2·foot.
        if (c.pnbr[k] >= 0)
          relVec(slotOf(c.pnbr[k]), pix, piy, piz, conn);
        if (withForceGeom)
          c.facetGeometryFrom(k, conn, area, dv);  // area vector (along conn) + dV
      } else {
        if (withForceGeom)
          c.facetGeometry(k, area, dv, conn);  // area vector + dV + connector
      }
      if (oMoment2.extent(0) > 0)
        oMoment2((size_t)base + idx) = c.faceMoment2(k);
      oNbr((size_t)base + idx) = c.pnbr[k];
      const size_t o = ((size_t)base + idx) * 3;
      for (int cc = 0; cc < 3; ++cc) {
        oArea(o + cc) = area[cc];
        oDV(o + cc) = dv[cc];
        oConn(o + cc) = conn[cc];
      }
    }
  }

  /// The gather half of buildCell: the worklist walk that clips the cell of grid-sorted slot pi
  /// on the fly (early wall clip, neighbour planes; candidate + near-miss recording when those
  /// outputs are sized), leaving the neighbour-clipped cell in `c` — the SDF clip, status and
  /// publish are finishCell's. Returns false for an empty power cell (a clip emptied it). Shared by
  /// buildCell and the pore-space export (pore_cells.hpp), which keeps the cell instead of
  /// publishing it.
  KOKKOS_INLINE_FUNCTION bool gatherCell(int pi, Cell& c, Real& pix, Real& piy, Real& piz,
                                         Real& wSelf, int& ncRec, int& nnRec) const {
    // Voronoi (Weighted=false) uses the bisector plane + security-radius early-out. Power
    // (Weighted=true) uses the radical plane offset ½(|r|²+w_self−w_nbr) — which can be negative
    // (the seed can lie OUTSIDE its own cell; the clip stores such a plane sign-safe) so the
    // bisector security certificate is invalid; Power walks the weight-aware reach instead.
    const int i = binned(pi);
    pix = posSorted(3 * pi + 0);
    piy = posSorted(3 * pi + 1);
    piz = posSorted(3 * pi + 2);
    int cx, cy, cz;
    homeCell(pix, piy, piz, cx, cy, cz);
    const int base = subBase(pix, piy, piz);
    c.initBox(Lx, Ly, Lz);
    wSelf = Real(0);
    if constexpr (Weighted)
      wSelf = wSorted(pi);
    bool emptied = false;  // Power: a clip took every vertex — the power cell is empty
    // Early wall clip (rung C4/B follow-up): the tangent plane at the SEED'S OWN FOOT on the wall
    // bounds the cell toward the solid before any neighbour is gathered. Without it a cell next
    // to a curved wall extends through the solid to the far side until the SDF clip runs after
    // the gather — for nearly cospherical seeds (a wall-adapted shell around a sphere) every
    // shell seed then neighbours every other through the sphere's centre and the plane cap
    // overflows at any capacity. The plane is the first wall facet; the full clip refines it.
    if constexpr (!std::is_same_v<Sdf, NoSdf>) {
      const Real phi0 = sdf.eval(pix, piy, piz);
      if (phi0 > Real(0)) {
        Real g[3];
        sdfGradient(sdf, pix, piy, piz, g);
        const Real gl = Kokkos::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (gl > Real(0)) {
          // RETREATED by φ₀ into the solid (plane at 2φ₀): the tangent plane itself would cut the
          // fluid sliver between it and a convex wall (w²/2R deep at lateral distance w — measured
          // 1 % of the fluid volume on the sphere array); at 2φ₀ it only bounds the reach, the
          // vertex-foot clip (A0/A1) then places the exact wall facets.
          const Real pdir[3] = {-g[0] / gl, -g[1] / gl, -g[2] / gl};
          c.clip(pdir, Real(2) * phi0, kBoundaryFacet);
        }
      }
    }

    // The worklist is sorted by nearest-corner dist², so once wlRmin exceeds the reachability
    // radius every remaining block is too far to cut — break. Voronoi keeps the exact bisector
    // certificate (secR2 = 2·rSqMax, break at wlRmin > 2·secR2 = 4·rSqMax) so the unweighted path
    // stays byte-identical. Power uses the weight-aware reach (blockReachSq) with the global max
    // weight.
    Real secR2 = Real(2) * c.maxVertexRsq();  // Voronoi
    Real reachSq =
        PlanePolicy::template blockReachSq<Real>(c.maxVertexRsq(), wSelf, wMaxAll);  // Pow
    ncRec = 0;  // Part-II: count of recorded candidate (skin) ids for this cell
    const bool emitNear = oNear.extent(0) > 0 && nearCap > 0;
    nnRec = 0;  // near-miss candidates recorded for this cell
    // With near-miss emission the worklist reach grows by the margin: a plane can miss the cell
    // by less than the margin while its seed sits beyond the security radius.
    const Real nm = emitNear ? nearMargin : Real(0);
    for (int list = 0; list < 2; ++list) {
      const int listEnd = list == 0 ? nOffFirst : nOff;
      for (int g = list == 0 ? 0 : nOffFirst; g < listEnd && !c.overflow && !emptied; ++g) {
        if constexpr (Weighted) {
          const Real rr = Kokkos::sqrt(reachSq) + Real(2) * nm;
          if (wlRmin(base + g) > rr * rr)
            break;
        } else {
          // sorted ⇒ rest are farther; cell closed. Break radius² = 4·rSqMax = 2·secR2, extended to
          // (2·rmax + 2·margin)² when near-misses are recorded.
          const Real rr = Kokkos::sqrt(Real(2) * secR2) + Real(2) * nm;
          if (wlRmin(base + g) > rr * rr)
            break;
        }
        const int gc = worklistCell(base, g, cx, cy, cz);
        for (int q = cellStart(gc); q < cellStart(gc + 1) && !c.overflow && !emptied; ++q) {
          if (q == pi)
            continue;
          if (haveGid && gidSorted(q) == gidSorted(pi))
            continue;
          // A seed already clipped is a SECOND PERIODIC IMAGE reaching the worklist (a large cell
          // whose search radius, block-rounded and extended by the near-miss margin, passes half
          // the box): keep the first, nearest image — the min-image the re-evaluation rebuilds —
          // and skip the rest, or the resident topology carries two planes for one neighbour and
          // re-evaluates to a different cell (measured on a wall-hugging cell: 1.24e-3 vs 2.3e-4).
          {
            const int id = binned(q);
            bool dup = false;
            for (int k = 6; k < c.np && !dup; ++k)
              dup = (c.pnbr[k] == id);
            if (dup)
              continue;
          }
          // record the examined neighbour as a skin candidate (within the worklist's security
          // reach), capped.
          if (emitCand && ncRec < candCap)
            oCand[(size_t)i * candCap + ncRec++] = binned(q);
          Real pv[3];
          relVec(q, pix, piy, piz, pv);
          Real wNbr = Real(0);
          if constexpr (Weighted)
            wNbr = wSorted(q);
          const Real off = PlanePolicy::template offsetFromRel<Real>(pv, wSelf, wNbr);
          if constexpr (Weighted) {
            // Power: d = ½(|r|²+w_i−w_j) may be ≤ 0 (the seed lies outside this half-space); the
            // clip stores the plane sign-safe, and a plane that takes every vertex empties the
            // cell. Conservative cull, d > 0 only: r·v ≤ |r|·√rSqMax, so |r|²·rSqMax ≤ d² ⇒ no cut.
            const Real rho = pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2];
            if (!emitNear && off > Real(0) && rho * c.maxVertexRsq() <= off * off)
              continue;  // provably beyond reach
            Real gap;
            if (c.clip(pv, off, binned(q), emitNear ? &gap : nullptr)) {
              if (c.nt == 0) {  // the power cell is empty: stop the gather
                emptied = true;
                break;
              }
              reachSq = PlanePolicy::template blockReachSq<Real>(c.maxVertexRsq(), wSelf, wMaxAll);
            } else if (emitNear && gap > -nm) {
              if (nnRec < nearCap)
                oNear[(size_t)i * nearCap + nnRec] = binned(q);
              ++nnRec;
            }
          } else {
            if (!emitNear && off >= secR2)
              continue;  // beyond the radius: cannot cut (bisector certificate)
            Real gap;
            if (c.clip(pv, off, binned(q), emitNear ? &gap : nullptr)) {
              secR2 = Real(2) * c.maxVertexRsq();
            } else if (emitNear && gap > -nm) {
              if (nnRec < nearCap)
                oNear[(size_t)i * nearCap + nnRec] = binned(q);
              ++nnRec;
            }
          }
        }
      }
    }
    return !emptied;
  }

  /// Build the cell owning grid-sorted slot pi, writing the published outputs at the original
  /// seed index binned(pi). Worklist gather (gatherCell), then finishCell: SDF clip, status,
  /// volume and the per-facet CSR.
  KOKKOS_INLINE_FUNCTION void buildCell(int pi) const {
    const int i = binned(pi);
    Cell c;
    Real pix, piy, piz, wSelf;
    int ncRec, nnRec;
    const bool nonEmpty = gatherCell(pi, c, pix, piy, piz, wSelf, ncRec, nnRec);
    (void)nonEmpty;  // only a power cell can be emptied by its neighbours
    const bool emitNear = oNear.extent(0) > 0 && nearCap > 0;
    if constexpr (Weighted) {
      // Empty power cell: exact, published with zero volume and no facets (kEmpty | kBuried). No
      // SDF clip and no completeness test: a subset of the constraints that is already empty
      // certifies emptiness.
      if (!nonEmpty) {
        status(i) = kEmpty | kBuried;
        facetCount(i) = 0;
        cellFacetBase(i) = 0;
        cellVol(i) = Real(0);
        if (emitTopo)
          emitEmptyTopo(i);
        if (emitCand)
          oCandCnt(i) = ncRec;
        if (emitNear)
          oNearCnt(i) = 0;
        return;
      }
    }
    if (emitCand)
      oCandCnt(i) = ncRec;
    if (emitNear)
      oNearCnt(i) = nnRec > nearCap ? nearCap + 1 : nnRec;  // nearCap+1 = overflow marker
    finishCell(c, i, pix, piy, piz, wSelf);
  }
};

/// Build the cells of the grid-sorted slots [0, numSlots) whose original index is below `nBuild`;
/// with `onlyIncomplete` those of them that an earlier launch marked kIncomplete.
template <class Builder>
void launchCellBuild(const Builder& op, int numSlots, int nBuild, bool onlyIncomplete) {
  Kokkos::parallel_for(
      "tess.build", Kokkos::RangePolicy<peclet::core::ExecSpace>(0, numSlots),
      KOKKOS_LAMBDA(const int pi) {
        const int i = op.binned(pi);
        if (i >= nBuild)
          return;  // candidate-only seed: skip its cell
        if (onlyIncomplete && !(op.status(i) & kIncomplete))
          return;
        op.buildCell(pi);
      });
}

/// All cells of a build: with the window of `grid`, and where that was cut to fit the box and is
/// too small for a cell, that cell again with `wholeBoxWindow`.
template <class Real, class Builder>
void buildAllCells(const Builder& op, const TessGrid<Real>& grid, WorklistCache<Real>* wlc,
                   int nBuild) {
  launchCellBuild(op, grid.N, nBuild, false);
  if (grid.windowCut &&
      countStatus(op.status, static_cast<int>(op.status.extent(0)), kIncomplete) > 0) {
    Builder wide = op;
    wide.setWindow(wholeBoxWindow(grid, wlc));
    launchCellBuild(wide, grid.N, nBuild, true);
  }
}

/// Copy a per-facet array of `stride` entries from a cell-contiguous over-buffer (cell i's
/// facets at `from(i)`) to a CSR at `to(i)`, `count(i)` facets per cell — the cold build's
/// finish-order to cell-order pack.
template <class D, class S>
void packFacetsByCell(const char* label, const Kokkos::View<D*, peclet::core::MemSpace>& dst,
                      const Kokkos::View<S*, peclet::core::MemSpace>& src, int stride,
                      const Kokkos::View<int*, peclet::core::MemSpace>& from,
                      const Kokkos::View<int*, peclet::core::MemSpace>& to,
                      const Kokkos::View<int*, peclet::core::MemSpace>& count) {
  using Exec = peclet::core::ExecSpace;
  const int N = static_cast<int>(count.extent(0));
  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        const size_t o = (size_t)from(i) * stride, p = (size_t)to(i) * stride;
        const size_t n = (size_t)count(i) * stride;
        for (size_t k = 0; k < n; ++k)
          dst(p + k) = static_cast<D>(src(o + k));
      });
}

namespace detail {
/// The cold build's facet over-buffers (and the opt-in facet-edge and second-moment ones) with
/// their atomic cursors, allocated at the current caps.
template <class Real>
struct TessOverBuffers {
  using MemSpace = peclet::core::MemSpace;
  size_t facetCap = 0, edgeCap = 0;
  bool withAreaGrad = false, withMoments = false;
  Kokkos::View<int*, MemSpace> oNbr;
  Kokkos::View<Real*, MemSpace> oArea, oDV, oConn;
  Kokkos::View<int*, MemSpace> facetCursor;
  Kokkos::View<int*, MemSpace> oEdgeOff, oEdgeCnt, oEdgeFacet, edgeCursor;
  Kokkos::View<Real*, MemSpace> oEdgeGrad, oEdgeLen;
  Kokkos::View<Real*, MemSpace> oMoment2;  // Track B (B1): per-facet second moments (opt-in)

  void init(size_t facetCap_, bool withAreaGrad_, bool withMoments_) {
    facetCap = facetCap_;
    withAreaGrad = withAreaGrad_;
    withMoments = withMoments_;
    facetCursor = Kokkos::View<int*, MemSpace>("facetCursor", 1);  // zero-initialised
    // Rung A3: facet-edge area-Jacobian over-buffer (opt-in). A face has ~5.2 edges on average
    // (Poisson–Voronoi), so ~6.2 entries per facet incl. the self slot; cap at 8 per facet — the
    // same estimate-then-exact rule as the facet cap (its cursor is the exact edge demand too).
    edgeCap = withAreaGrad ? facetCap * 8 : 0;
    if (withAreaGrad)
      edgeCursor = Kokkos::View<int*, MemSpace>("edgeCursor", 1);
    alloc();
  }

  // (Re)allocate every over-buffer at the current caps and rewind the cursors.
  void alloc() {
    using Kokkos::view_alloc;
    using Kokkos::WithoutInitializing;
    oNbr = Kokkos::View<int*, MemSpace>(view_alloc(std::string("oNbr"), WithoutInitializing),
                                        facetCap);
    oArea = Kokkos::View<Real*, MemSpace>(view_alloc(std::string("oArea"), WithoutInitializing),
                                          facetCap * 3);
    oDV = Kokkos::View<Real*, MemSpace>(view_alloc(std::string("oDV"), WithoutInitializing),
                                        facetCap * 3);
    oConn = Kokkos::View<Real*, MemSpace>(view_alloc(std::string("oConn"), WithoutInitializing),
                                          facetCap * 3);
    Kokkos::deep_copy(facetCursor, 0);
    if (withAreaGrad) {
      oEdgeOff = Kokkos::View<int*, MemSpace>(
          view_alloc(std::string("oEdgeOff"), WithoutInitializing), facetCap);
      oEdgeCnt = Kokkos::View<int*, MemSpace>(
          view_alloc(std::string("oEdgeCnt"), WithoutInitializing), facetCap);
      oEdgeFacet = Kokkos::View<int*, MemSpace>(
          view_alloc(std::string("oEdgeFacet"), WithoutInitializing), edgeCap);
      oEdgeGrad = Kokkos::View<Real*, MemSpace>(
          view_alloc(std::string("oEdgeGrad"), WithoutInitializing), edgeCap * 3);
      oEdgeLen = Kokkos::View<Real*, MemSpace>(
          view_alloc(std::string("oEdgeLen"), WithoutInitializing), edgeCap * 4);
      Kokkos::deep_copy(edgeCursor, 0);
    }
    if (withMoments)
      oMoment2 = Kokkos::View<Real*, MemSpace>(
          view_alloc(std::string("oMoment2"), WithoutInitializing), facetCap);
  }
};

/// The cold build pass: one thread per grid-sorted slot (candidate-only seeds skipped). When the
/// facet or edge over-buffer estimate was too small, the cursors hold the exact demand: re-allocate
/// at that size and rebuild (at most twice). Returns the number of rebuilds.
template <class Real, class Builder>
int runCellBuild(Builder& op, TessOverBuffers<Real>& bufs, const TessGrid<Real>& grid,
                 WorklistCache<Real>* wlc, int nBuild, bool prof) {
  using MemSpace = peclet::core::MemSpace;
  int nFacetsRaw = 0, nEdgesRaw = 0;
  int overBufferRebuilds = 0;
  for (int attempt = 0;; ++attempt) {
    buildAllCells(op, grid, wlc, nBuild);
    Kokkos::deep_copy(nFacetsRaw, Kokkos::subview(bufs.facetCursor, 0));
    if (bufs.withAreaGrad)
      Kokkos::deep_copy(nEdgesRaw, Kokkos::subview(bufs.edgeCursor, 0));
    const bool facetOver = (size_t)nFacetsRaw > bufs.facetCap;
    const bool edgeOver = bufs.withAreaGrad && (size_t)nEdgesRaw > bufs.edgeCap;
    if (!(facetOver || edgeOver) || attempt >= 2)
      break;
    // The estimate was too small: the cursors hold the exact demand. Re-allocate at that size
    // and rebuild; every per-cell output is rewritten by the second pass (the cell builder
    // assigns, never accumulates, and the cursors are rewound), so nothing stale survives.
    if (facetOver)
      bufs.facetCap = (size_t)nFacetsRaw;
    if (edgeOver)
      bufs.edgeCap = (size_t)nEdgesRaw;
    ++overBufferRebuilds;
    if (prof)
      std::fprintf(stderr, "[tess.build] over-buffer exceeded (facets %d, edges %d): rebuilding\n",
                   nFacetsRaw, nEdgesRaw);
    // Release the first attempt's buffers (both the locals and the builder's copies) BEFORE
    // allocating the larger ones, so the peak stays at one over-buffer set, not two.
    Kokkos::fence();
    op.oNbr = bufs.oNbr = Kokkos::View<int*, MemSpace>();
    op.oArea = bufs.oArea = Kokkos::View<Real*, MemSpace>();
    op.oDV = bufs.oDV = Kokkos::View<Real*, MemSpace>();
    op.oConn = bufs.oConn = Kokkos::View<Real*, MemSpace>();
    op.oEdgeOff = bufs.oEdgeOff = Kokkos::View<int*, MemSpace>();
    op.oEdgeCnt = bufs.oEdgeCnt = Kokkos::View<int*, MemSpace>();
    op.oEdgeFacet = bufs.oEdgeFacet = Kokkos::View<int*, MemSpace>();
    op.oEdgeGrad = bufs.oEdgeGrad = Kokkos::View<Real*, MemSpace>();
    op.oEdgeLen = bufs.oEdgeLen = Kokkos::View<Real*, MemSpace>();
    op.oMoment2 = bufs.oMoment2 = Kokkos::View<Real*, MemSpace>();
    bufs.alloc();
    op.oNbr = bufs.oNbr;
    op.oArea = bufs.oArea;
    op.oDV = bufs.oDV;
    op.oConn = bufs.oConn;
    op.facetCap = bufs.facetCap;
    op.oEdgeOff = bufs.oEdgeOff;
    op.oEdgeCnt = bufs.oEdgeCnt;
    op.oEdgeFacet = bufs.oEdgeFacet;
    op.oEdgeGrad = bufs.oEdgeGrad;
    op.oEdgeLen = bufs.oEdgeLen;
    op.edgeCap = bufs.edgeCap;
    op.oMoment2 = bufs.oMoment2;
  }
  return overBufferRebuilds;
}

/// Pack the over-buffers into the published CSR ordered by cell index (facet neighbour, area,
/// connector, connecting vector, the opt-in wall FD outputs and second moments). Returns the
/// number of published facets.
template <class Real>
int publishFacetCsr(TessellationView<Real>& view, TessOverBuffers<Real>& bufs,
                    const Kokkos::View<int*, peclet::core::MemSpace>& cellFacetBase,
                    const Kokkos::View<int*, peclet::core::MemSpace>& facetCount,
                    const Kokkos::View<Real*, peclet::core::MemSpace>& cellVol,
                    const Kokkos::View<Real*, peclet::core::MemSpace>& oWallDV,
                    const Kokkos::View<Real*, peclet::core::MemSpace>& oWallDA, int N) {
  using MemSpace = peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  using Kokkos::view_alloc;
  using Kokkos::WithoutInitializing;
  Kokkos::View<int*, MemSpace> pubBase(
      view_alloc(std::string("cellFacetOffset"), WithoutInitializing), N);
  int nFacets = 0;
  {
    auto fc = facetCount;
    auto pb = pubBase;
    Kokkos::parallel_scan(
        "tess.facetScan", Kokkos::RangePolicy<Exec>(0, N),
        KOKKOS_LAMBDA(const int i, int& upd, const bool fin) {
          if (fin)
            pb(i) = upd;
          upd += fc(i);
        },
        nFacets);
  }
  view.cellFacetOffset = pubBase;
  view.cellFacetCount = facetCount;
  view.cellVolume = cellVol;
  view.cellSeedId =
      Kokkos::View<gid_t*, MemSpace>(view_alloc(std::string("cellSeedId"), WithoutInitializing), N);
  {
    auto vSeed = view.cellSeedId;
    Kokkos::parallel_for(
        "tess.seedId", Kokkos::RangePolicy<Exec>(0, N),
        KOKKOS_LAMBDA(const int i) { vSeed(i) = (gid_t)i; });
  }

  // Pack each over-buffer component into a right-sized published view, then free the
  // source immediately. Copying-and-freeing one array at a time holds peak memory at
  // ~(over-buffer + one compact array) instead of (over-buffer + full compact CSR) —
  // the latter OOM'd the GPU at large N. numFacets() == nFacets, so the CSR contract is
  // intact (consumers see correctly sized views). The fence before each free ensures the
  // copy completed before the source is released.
  view.facetNeighbor = Kokkos::View<gid_t*, MemSpace>(
      view_alloc(std::string("facetNeighbor"), WithoutInitializing), nFacets);
  packFacetsByCell("tess.packNbr", view.facetNeighbor, bufs.oNbr, 1, cellFacetBase, pubBase,
                   facetCount);
  Kokkos::fence();
  bufs.oNbr = Kokkos::View<int*, MemSpace>();

  view.facetArea = Kokkos::View<Real*, MemSpace>(
      view_alloc(std::string("facetArea"), WithoutInitializing), (size_t)nFacets * 3);
  packFacetsByCell("tess.packArea", view.facetArea, bufs.oArea, 3, cellFacetBase, pubBase,
                   facetCount);
  Kokkos::fence();
  bufs.oArea = Kokkos::View<Real*, MemSpace>();

  view.facetConnect = Kokkos::View<Real*, MemSpace>(
      view_alloc(std::string("facetConnect"), WithoutInitializing), (size_t)nFacets * 3);
  packFacetsByCell("tess.packDV", view.facetConnect, bufs.oDV, 3, cellFacetBase, pubBase,
                   facetCount);
  Kokkos::fence();
  bufs.oDV = Kokkos::View<Real*, MemSpace>();

  view.facetConnVec = Kokkos::View<Real*, MemSpace>(
      view_alloc(std::string("facetConnVec"), WithoutInitializing), (size_t)nFacets * 3);
  packFacetsByCell("tess.packConn", view.facetConnVec, bufs.oConn, 3, cellFacetBase, pubBase,
                   facetCount);
  if (oWallDV.extent(0) > 0) {
    view.cellWallDV = oWallDV;
    view.cellWallDA = oWallDA;
  }
  if (bufs.withMoments) {
    view.facetMoment2 = Kokkos::View<Real*, MemSpace>(
        view_alloc(std::string("facetMoment2"), WithoutInitializing), nFacets);
    packFacetsByCell("tess.packMoment2", view.facetMoment2, bufs.oMoment2, 1, cellFacetBase,
                     pubBase, facetCount);
  }
  return nFacets;
}

/// Rung A3: the facet-edge area-Jacobian CSR. Each cell's edges are contiguous in the edge
/// over-buffer (one reservation per cell, starting at its first facet's offset); they move to a
/// per-cell prefix sum of the edge counts, and the facet indices they hold move with their cell.
template <class Real>
void publishEdgeCsr(TessellationView<Real>& view, TessOverBuffers<Real>& bufs,
                    const Kokkos::View<int*, peclet::core::MemSpace>& cellFacetBase,
                    const Kokkos::View<int*, peclet::core::MemSpace>& facetCount, int N,
                    int nFacets) {
  using MemSpace = peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  using Kokkos::view_alloc;
  using Kokkos::WithoutInitializing;
  Kokkos::View<int*, MemSpace> pubEBase(
      view_alloc(std::string("tess.edgeBase"), WithoutInitializing), N);
  int nEdges = 0;
  {
    auto ob = cellFacetBase;
    auto fc = facetCount;
    auto ec = bufs.oEdgeCnt;
    auto pe = pubEBase;
    Kokkos::parallel_scan(
        "tess.edgeScan", Kokkos::RangePolicy<Exec>(0, N),
        KOKKOS_LAMBDA(const int i, int& upd, const bool fin) {
          int ne = 0;
          for (int k = 0; k < fc(i); ++k)
            ne += ec(ob(i) + k);
          if (fin)
            pe(i) = upd;
          upd += ne;
        },
        nEdges);
  }
  view.facetEdgeOffset = Kokkos::View<int*, MemSpace>(
      view_alloc(std::string("facetEdgeOffset"), WithoutInitializing), nFacets);
  view.facetEdgeCount = Kokkos::View<int*, MemSpace>(
      view_alloc(std::string("facetEdgeCount"), WithoutInitializing), nFacets);
  view.edgeFacet = Kokkos::View<int*, MemSpace>(
      view_alloc(std::string("edgeFacet"), WithoutInitializing), nEdges);
  view.edgeAreaGrad = Kokkos::View<Real*, MemSpace>(
      view_alloc(std::string("edgeAreaGrad"), WithoutInitializing), (size_t)nEdges * 3);
  view.edgeLength = Kokkos::View<Real*, MemSpace>(
      view_alloc(std::string("edgeLength"), WithoutInitializing), nEdges);
  auto ob = cellFacetBase;
  auto pb = view.cellFacetOffset;
  auto fc = facetCount;
  auto pe = pubEBase;
  auto sOff = bufs.oEdgeOff, sCnt = bufs.oEdgeCnt, sFacet = bufs.oEdgeFacet;
  auto sGrad = bufs.oEdgeGrad, sLen = bufs.oEdgeLen;
  auto dOff = view.facetEdgeOffset, dCnt = view.facetEdgeCount, dFacet = view.edgeFacet;
  auto dGrad = view.edgeAreaGrad, dLen = view.edgeLength;
  Kokkos::parallel_for(
      "tess.packEdges", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        const int n = fc(i);
        if (n == 0)
          return;
        const int o = ob(i), p = pb(i), shift = p - o;
        const int e0 = sOff(o), pe0 = pe(i);
        int ne = 0;
        for (int k = 0; k < n; ++k) {
          dOff(p + k) = sOff(o + k) - e0 + pe0;
          dCnt(p + k) = sCnt(o + k);
          ne += sCnt(o + k);
        }
        for (int e = 0; e < ne; ++e) {
          dFacet(pe0 + e) = sFacet(e0 + e) + shift;
          for (int cc = 0; cc < 3; ++cc)
            dGrad((size_t)(pe0 + e) * 3 + cc) = sGrad((size_t)(e0 + e) * 3 + cc);
          dLen(pe0 + e) = sLen((size_t)(e0 + e) * 4);
        }
      });
}

/// The profile's max published facets per cell (Max-reduce over the per-cell facet count).
template <int kMaxT>
void printMaxFacets(const Kokkos::View<int*, peclet::core::MemSpace>& facetCount, int N) {
  using Exec = peclet::core::ExecSpace;
  // Max published facets/cell — the empirical bound for sizing a shrunk shared cell
  // (vertices ~ 2·facets - 4). Reduce over the per-cell facet count.
  int maxF = 0;
  auto fc = facetCount;
  Kokkos::parallel_reduce(
      "tess.maxFacets", Kokkos::RangePolicy<Exec>(0, N),
      KOKKOS_LAMBDA(const int c, int& m) { m = fc(c) > m ? fc(c) : m; }, Kokkos::Max<int>(maxF));
  std::fprintf(stderr, "[tess N=%d] maxFacets/cell=%d (=> maxVerts ~ %d; CAP=%d)\n", N, maxF,
               2 * maxF - 4, kMaxT);
}
}  // namespace detail

/**
 * Build the full tessellation on device.
 *
 * @param posFlat  device positions, x-fastest per seed (3*i + k), in [0,L).
 * @param weight   device per-seed weights (size N) for the Power policy; ignored
 *                 (may be empty) when Weighted == false.
 * @param N        number of seeds.
 * @param L        periodic box extent.
 * @param sw       grid-block half-width (default 4; coverage = sw·cellSize). In a box with few grid
 *                 cells on an axis it is cut to fit; a cell that reaches further is then built
 *                 with all seeds within half the box (wholeBoxWindow).
 * @param densityCount  seed count to derive the grid spacing from (cellSize ~
 *                 mean spacing). Defaults to N. In the distributed case the seeds
 *                 are a clustered owned+ghost subset, so pass the GLOBAL count to
 *                 keep the grid at the true local density.
 * @param nBuild   build a cell only for seeds whose ORIGINAL index is < nBuild;
 *                 the rest are still used as cut candidates (neighbours) but their own
 *                 cell is skipped. Defaults to N (build all). In the distributed case
 *                 the ghosts are appended after the nOwned owned seeds, so passing
 *                 nOwned tessellates only the kept (owned) cells — the ghost cells are
 *                 needed only as cutting seeds, so building them is wasted work (~the
 *                 ghost fraction of the cold build).
 * @param profile  print the timing (grid / build / CSR), the worklist size, over-buffer
 *                 rebuilds and max facets per cell on stderr (the API's profile switch; the
 *                 result's overBufferRebuilds reports the rebuilds without it).
 */
template <class Real, bool Weighted, class Sdf = NoSdf, int MAXP = kMaxPlanes,
          int MAXT = kMaxTriangles>
TessellatorResult<Real> buildTessellation(
    const Kokkos::View<Real*, peclet::core::MemSpace>& posFlat,
    const Kokkos::View<Real*, peclet::core::MemSpace>& weight, int N, const Real L[3],
    int sw = kSearchWindow, int densityCount = -1,
    Kokkos::View<long*, peclet::core::MemSpace> gid = {}, Sdf sdf = {}, bool withForceGeom = true,
    int nBuild = -1, Kokkos::View<int*, peclet::core::MemSpace> outNp = {},
    Kokkos::View<int*, peclet::core::MemSpace> outNt = {},
    Kokkos::View<int*, peclet::core::MemSpace> outPnbr = {},
    Kokkos::View<unsigned*, peclet::core::MemSpace> outTri = {},
    Kokkos::View<int*, peclet::core::MemSpace> outCand = {},
    Kokkos::View<int*, peclet::core::MemSpace> outCandCnt = {}, int candCap = 0,
    WorklistCache<Real>* wlc = nullptr, WallStore<Real> outWall = {}, bool withAreaGrad = false,
    Kokkos::View<int*, peclet::core::MemSpace> outNear = {},
    Kokkos::View<int*, peclet::core::MemSpace> outNearCnt = {}, int nearCap = 0,
    Real nearMargin = Real(0), bool withWallFD = false, bool withMoments = false,
    bool profile = false) {
  using peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  // Part-II optional outputs (see CellBuilder): emit the resident topology store / candidate skin
  // list only when the caller supplies sized views (so existing callers, passing none, are
  // byte-for-byte unaffected).
  const bool emitTopo = outNp.extent(0) == static_cast<size_t>(N);
  const bool emitCand = outCand.extent(0) > 0 && candCap > 0;
  // Optional global ids: skip a candidate sharing the cell's own id (its periodic
  // self-image, which can wrap exactly onto the seed -> a degenerate zero-distance
  // cut). Mirrors the legacy processNbrs `itr->id == m_id` guard. In the
  // single-domain case (gid empty) only the same local index is skipped.
  const bool haveGid = gid.extent(0) == static_cast<size_t>(N);
  // Seeds with original index >= nBuildEff are candidate-only (their cell is skipped).
  const int nBuildEff = (nBuild >= 0 && nBuild < N) ? nBuild : N;

  // `profile`: the timing / over-buffer report on stderr (the API's profile switch —
  // Tessellation.diagnostics.set_profile — not an environment variable, QUALITY_PLAN D3/G.7).
  const bool prof = profile;
  Kokkos::Timer ptimer;
  double tGrid = 0, tBuild = 0, tCsr = 0;

  // Counting-sort grid + presorted worklist. Factored into buildTessGrid so the SAME grid backs
  // both this cold build and the moving-point subset gather (device/subset_gather.hpp); pure code
  // motion, so the cold-build output is byte-for-byte unchanged.
  auto grid = buildTessGrid<Real, Weighted>(posFlat, weight, N, L, sw, densityCount, gid, wlc);
  const Real Lx = grid.Lx, Ly = grid.Ly, Lz = grid.Lz;
  const Real icx = grid.icx, icy = grid.icy, icz = grid.icz, coverage = grid.coverage;
  const int dimx = grid.dimx, dimy = grid.dimy, dimz = grid.dimz;
  const int nOff = grid.nOff, wlS = grid.wlS;
  const bool useMorton = grid.useMorton;

  if (prof) {
    Kokkos::fence();
    tGrid = ptimer.seconds();
    ptimer.reset();
  }

  // --- pass 1: build each cell, record volume / facet count / status and the
  //     per-cell facet records (neighbour id + area vector) into a temp slab ---
  Kokkos::View<Real*, MemSpace> cellVol("cellVol", N);
  Kokkos::View<int*, MemSpace> facetCount("facetCount", N);
  Kokkos::View<int*, MemSpace> status("status", N);
  Kokkos::View<int*, MemSpace> cellFacetBase("cellFacetBase", N);  // per-cell facet base
  // Facet over-buffer + atomic cursor: the build packs each cell's facets directly into
  // a single contiguous CSR-layout buffer via atomic_fetch_add (one-pass "fusion") — no
  // fixed-stride temp slab, no exclusive scan, and the connecting vector is the cut's own
  // plane vector (no minimal-image recompute). The buffer is over-allocated to a tight
  // facet cap; the used prefix [0,nFacets) is copied to a compact view at the end.
  // Per-cell facet cap: MAXF_TMP (the class constant) is the most facets one Voronoi/Power
  // cell may publish (a single cell rarely exceeds ~40 faces); bounds the per-cell `faces[]`
  // stack array.
  // Global over-buffer capacity: the published CSR holds the *sum* of all cells'
  // facets ≈ N × mean-faces-per-cell (~15.5 for random Poisson–Voronoi). Sizing it at
  // N × MAXF_TMP over-allocated ~3× and OOM'd the GPU at large N (≈15 GB at N=4M). A
  // mean-facet estimate with headroom (N×18, ~16% over the aggregate mean) is the FIRST
  // attempt. It is only an estimate: a wall-heavy tessellation (a concave SDF wall runs
  // every wall cell to the 24-cut cap, ~40 faces per wall cell) exceeds it, and the cells
  // that lose the race for the tail of the buffer are then published with NO facets — a
  // thread-scheduling-dependent set (measured: 400–600 of 12000 cavity cells, wall-facet
  // counts 19983 vs 20845 run to run). The cursor's final value is the EXACT demand (every
  // cell reserves before it checks), so on overflow the over-buffers are re-allocated at
  // that demand and the build is re-run — the rare case pays one more build; the result
  // never depends on which cells finished last.
  constexpr size_t kMeanFacets = 18;
  const size_t facetCap = (size_t)N * kMeanFacets;
  detail::TessOverBuffers<Real> bufs;
  bufs.init(facetCap, withAreaGrad, withMoments);
  // Rung A1 (force half): per-cell wall FD outputs (opt-in; SDF builds only).
  Kokkos::View<Real*, MemSpace> oWallDV, oWallDA;
  if (withWallFD && !std::is_same_v<Sdf, NoSdf>) {
    oWallDV = Kokkos::View<Real*, MemSpace>("cellWallDV", (size_t)N * 3);
    oWallDA = Kokkos::View<Real*, MemSpace>("cellWallDA", (size_t)N * 3);
  }
  if (prof)
    std::fprintf(stderr, "[worklist] sw=%d nOff=%d\n", grid.sw, nOff);

  // Build each cell: one thread per cell (RangePolicy), the compact ConvexCell in the
  // per-thread frame, the cut applied on the fly. Same path on every backend (ConvexCell is
  // lean enough that the worklist + geometry run well on the GPU without a team variant).
  Kokkos::View<unsigned char*, MemSpace>
      noPoke4;  // cold build does not emit the cert plane set (TrackAdj=false)

  // Global max weight bounds the weight-aware worklist reach (Power only; 0 for Voronoi).
  Real wMaxAll = Real(0);
  if constexpr (Weighted) {
    if (weight.extent(0) == static_cast<size_t>(N)) {
      Kokkos::parallel_reduce(
          "wmax", Kokkos::RangePolicy<Exec>(0, N),
          KOKKOS_LAMBDA(int idx, Real& m) { m = weight(idx) > m ? weight(idx) : m; },
          Kokkos::Max<Real>(wMaxAll));
    }
  }

  CellBuilder<Real, Weighted, Sdf, false, MAXP, MAXT> op{grid.binned,
                                                         grid.posSorted,
                                                         grid.wSorted,
                                                         grid.gidSorted,
                                                         grid.cellStart,
                                                         grid.wlOff,
                                                         grid.wlRmin,
                                                         status,
                                                         cellVol,
                                                         facetCount,
                                                         cellFacetBase,
                                                         bufs.oNbr,
                                                         bufs.oArea,
                                                         bufs.oDV,
                                                         bufs.oConn,
                                                         bufs.facetCursor,
                                                         icx,
                                                         icy,
                                                         icz,
                                                         Lx,
                                                         Ly,
                                                         Lz,
                                                         coverage,
                                                         wMaxAll,
                                                         dimx,
                                                         dimy,
                                                         dimz,
                                                         nOff,
                                                         wlS,
                                                         useMorton,
                                                         haveGid,
                                                         withForceGeom,
                                                         bufs.facetCap,
                                                         sdf,
                                                         outNp,
                                                         outNt,
                                                         outPnbr,
                                                         outTri,
                                                         noPoke4,
                                                         outCand,
                                                         outCandCnt,
                                                         emitTopo,
                                                         emitCand,
                                                         candCap,
                                                         outWall,
                                                         bufs.oEdgeOff,
                                                         bufs.oEdgeCnt,
                                                         bufs.oEdgeFacet,
                                                         bufs.oEdgeGrad,
                                                         bufs.oEdgeLen,
                                                         bufs.edgeCursor,
                                                         bufs.edgeCap,
                                                         withAreaGrad,
                                                         outNear,
                                                         outNearCnt,
                                                         nearCap,
                                                         nearMargin,
                                                         oWallDV,
                                                         oWallDA,
                                                         bufs.oMoment2,
                                                         grid.slotOf};
  const int overBufferRebuilds = detail::runCellBuild(op, bufs, grid, wlc, nBuildEff, prof);

  if (prof) {
    Kokkos::fence();
    tBuild = ptimer.seconds();
    ptimer.reset();
  }

  // --- pack the over-buffer into a compact CSR ordered by cell index ---
  // The atomic packing leaves each cell's facets contiguous at cellFacetBase(i), but the cells in
  // finish order, which depends on the thread schedule. The published CSR is ordered by cell index
  // instead: a deterministic exclusive prefix sum of the per-cell facet counts (the base
  // reevalPublish uses too), and each cell's facets are copied from its over-buffer base to its
  // published base. A cell the over-buffer could not hold (count 0, flagged kOverflow) publishes
  // no facets.
  TessellationView<Real> view;
  const int nFacets =
      detail::publishFacetCsr(view, bufs, cellFacetBase, facetCount, cellVol, oWallDV, oWallDA, N);
  // Rung A3: the facet-edge area-Jacobian CSR.
  if (withAreaGrad)
    detail::publishEdgeCsr(view, bufs, cellFacetBase, facetCount, N, nFacets);
  Kokkos::fence();
  bufs.oConn = Kokkos::View<Real*, MemSpace>();

  if (prof) {
    tCsr = ptimer.seconds();
    std::fprintf(stderr, "[tess N=%d] grid=%.4fs build=%.4fs csr=%.4fs (build %.0f%%)\n", N, tGrid,
                 tBuild, tCsr, 100.0 * tBuild / (tGrid + tBuild + tCsr));
    detail::printMaxFacets<CellBuilder<Real, Weighted, Sdf, false, MAXP, MAXT>::kMaxT>(facetCount,
                                                                                       N);
  }

  TessellatorResult<Real> res;
  res.view = view;
  res.status = status;
  res.overBufferRebuilds = overBufferRebuilds;
  return res;
}

}  // namespace peclet::voro

#endif  // PECLET_VORO_TESSELLATOR_HPP
