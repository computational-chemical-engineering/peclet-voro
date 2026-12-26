/**
 * @file device/tess_grid.hpp
 * \brief The counting-sort grid + presorted worklist that drives the Voronoi gather — factored
 *        out of buildTessellation so the SAME grid backs both the cold build and the moving-point
 *        subset gather (Part II). There is exactly ONE gather path; this header builds the inputs
 *        it reads, `buildTessellation` (and `subsetGather`) consume them.
 *
 * `buildTessGrid` reproduces buildTessellation's first half verbatim (counting-sort bin -> scan ->
 * scatter -> grid-order reorder, then the per-sub-position worklist table) and returns a `TessGrid`
 * holding the grid-sorted inputs + the worklist + the grid scalars. It additionally fills `slotOf`
 * (the inverse of `binned`: original seed index -> grid-sorted slot), which the subset gather needs
 * to launch the cold-build kernel over an arbitrary list of ORIGINAL indices (the device analogue
 * of the legacy NbrList::setupSubset). The cold-build output stays byte-for-byte identical (pure
 * code motion — the kernels and their launch order are unchanged).
 *
 * Core header: Kokkos + core + morton, no physics.
 */
#ifndef PECLET_VORO_TESS_GRID_HPP
#define PECLET_VORO_TESS_GRID_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <Kokkos_Core.hpp>
#include <string>
#include <vector>

#include "morton/morton.hpp"  // suite spatial-index primitive (after Kokkos_Core: MORTON_HD->KOKKOS_FUNCTION)
#include "peclet/core/common/view.hpp"
#include "peclet/voro/params.hpp"             // kSearchWindow
#include "peclet/voro/tessellation_view.hpp"  // gid_t

namespace peclet::voro {

/// Bias added to each signed block offset (dx,dy,dz) so it packs into one int (8 bits
/// per axis) in the worklist table — a single load + bit-unpack in the hot gather loop
/// instead of three scattered loads. Block offsets stay within [-sw,sw], sw << 128.
constexpr int kWlOffBias = 128;

/// 3D Morton (Z-order) code of a grid cell, via the suite's morton library
/// (`Morton<3,21>`, software bit path on device — no BMI2; bit-identical to the
/// former hand-rolled magic-bits spread). Used to order the cell grid so a cell's
/// spatial neighbourhood is near it in memory — the gather then reads
/// near-contiguous cellStart/posSorted instead of chasing z-neighbours dimx*dimy
/// entries apart. Good to 21 bits/axis (grid indices are far below that).
KOKKOS_INLINE_FUNCTION int morton3(int x, int y, int z) {
  return static_cast<int>(morton::Morton<3, 21>::encode(static_cast<std::uint32_t>(x),
                                                        static_cast<std::uint32_t>(y),
                                                        static_cast<std::uint32_t>(z))
                              .code());
}

/// Grid-sorted inputs + presorted worklist + grid scalars. Trivially copyable (Views are
/// reference-counted handles), so it captures by value into device lambdas.
template <class Real>
struct TessGrid {
  using MemSpace = peclet::core::MemSpace;
  // Grid-sorted inputs (read by the gather).
  Kokkos::View<int*, MemSpace> binned;  // N: grid-sorted slot -> original seed index
  Kokkos::View<int*, MemSpace>
      slotOf;  // N: original seed index -> grid-sorted slot (inverse of binned)
  Kokkos::View<Real*, MemSpace> posSorted;   // 3N (grid order)
  Kokkos::View<Real*, MemSpace> wSorted;     // N (Power) or 0
  Kokkos::View<gid_t*, MemSpace> gidSorted;  // N (multi-domain) or 0
  Kokkos::View<int*, MemSpace> cellStart;    // ncellEff+1
  // Per-sub-position worklist (both backends).
  Kokkos::View<int*, MemSpace> wlOff;    // nSub*nOff : packed (dx,dy,dz)+kWlOffBias
  Kokkos::View<Real*, MemSpace> wlRmin;  // nSub*nOff : nearest-corner dist^2 (sorted)
  // Grid scalars.
  Real icx = 0, icy = 0, icz = 0, Lx = 0, Ly = 0, Lz = 0, minCsz = 0;
  /// The worklist of a seed holds every seed whose nearest image is within this distance.
  Real coverage = 0;
  /// The worklist is two lists, each in its own order: [0, nOffFirst) and [nOffFirst, nOff). Only
  /// wholeBoxWindow has a second one.
  int nOffFirst = 0;
  /// The window had to be made smaller than asked for, because the box has few grid cells on an
  /// axis. A cell that reaches beyond `coverage` is then built again with `wholeBoxWindow`.
  bool windowCut = false;
  int dimx = 0, dimy = 0, dimz = 0, sw = 0, nOff = 0, wlS = 0, N = 0;
  bool useMorton = false, haveGid = false;
};

/// A worklist table with the grid and the search width `sw` it was made for.
template <class Real>
struct WorklistTable {
  Kokkos::View<int*, peclet::core::MemSpace> wlOff;
  Kokkos::View<Real*, peclet::core::MemSpace> wlRmin;
  int nOff = 0, nOffFirst = 0, dimx = -1, dimy = -1, dimz = -1, sw = -1;
  Real cszx = 0, cszy = 0, cszz = 0;

  /// Give the table to `grid`, if it is the one of its dimensions, `sw` and cell sizes.
  bool load(TessGrid<Real>& grid, const Real csz[3]) const {
    if (!(dimx == grid.dimx && dimy == grid.dimy && dimz == grid.dimz && sw == grid.sw &&
          cszx == csz[0] && cszy == csz[1] && cszz == csz[2]))
      return false;
    grid.wlOff = wlOff;
    grid.wlRmin = wlRmin;
    grid.nOff = nOff;
    grid.nOffFirst = nOffFirst;
    return true;
  }
  void store(const TessGrid<Real>& grid, const Real csz[3]) {
    wlOff = grid.wlOff;
    wlRmin = grid.wlRmin;
    nOff = grid.nOff;
    nOffFirst = grid.nOffFirst;
    dimx = grid.dimx;
    dimy = grid.dimy;
    dimz = grid.dimz;
    sw = grid.sw;
    cszx = csz[0];
    cszy = csz[1];
    cszz = csz[2];
  }
};

/// Cache for the step-invariant presorted worklist tables (E3). A table depends only on the grid
/// dimensions, the search width `sw`, and the cell sizes `csz` — none of which change as the seeds
/// move — so a stepper that rebuilds the tessellation every step can reuse it instead of redoing
/// the host std::sort + two H2D copies each time. Held by value in the simulation (Views are
/// reference-counted handles); passed by pointer into buildTessGrid/buildTessellation. Holding the
/// Views in the owning object (not a function-local static) keeps them freed before
/// Kokkos::finalize.
template <class Real>
struct WorklistCache {
  WorklistTable<Real> window;    ///< of buildTessGrid
  WorklistTable<Real> wholeBox;  ///< of wholeBoxWindow
};

constexpr int kWorklistSub = 3;  ///< parts per axis of a grid cell, each with its own worklist

namespace detail {
/// Sort the grid offsets (offHx, offHy, offHz) by their distance from each of the 27 parts of a
/// grid cell: one worklist per part.
template <class Real>
void presortWorklist(const Real csz[3], const std::vector<int>& offHx,
                     const std::vector<int>& offHy, const std::vector<int>& offHz,
                     Kokkos::View<int*, peclet::core::MemSpace>& wlOff,
                     Kokkos::View<Real*, peclet::core::MemSpace>& wlRmin) {
  using Kokkos::view_alloc;
  using Kokkos::WithoutInitializing;
  const int nOff = (int)offHx.size();
  const int wlS = kWorklistSub;
  const int nSub = wlS * wlS * wlS;
  wlOff = Kokkos::View<int*, peclet::core::MemSpace>(
      view_alloc(std::string("wlOff"), WithoutInitializing), (size_t)nSub * nOff);
  wlRmin = Kokkos::View<Real*, peclet::core::MemSpace>(
      view_alloc(std::string("wlRmin"), WithoutInitializing), (size_t)nSub * nOff);
  auto hOff = Kokkos::create_mirror_view(wlOff);
  auto hRmin = Kokkos::create_mirror_view(wlRmin);
  const Real cszx = csz[0], cszy = csz[1], cszz = csz[2];
  // axis-aligned gap^2 between query sub-interval [a0,a1] and target block [b0,b1].
  auto axisGap = [](Real a0, Real a1, Real b0, Real b1) {
    Real g = std::max(Real(0), std::max(b0 - a1, a0 - b1));
    return g * g;
  };
  std::vector<int> idx(nOff);
  std::vector<Real> rmn(nOff);
  for (int sz = 0; sz < wlS; ++sz)
    for (int sy = 0; sy < wlS; ++sy)
      for (int sx = 0; sx < wlS; ++sx) {
        const int p = sx + wlS * (sy + wlS * sz);
        const Real ax0 = (Real)sx / wlS * cszx, ax1 = (Real)(sx + 1) / wlS * cszx;
        const Real ay0 = (Real)sy / wlS * cszy, ay1 = (Real)(sy + 1) / wlS * cszy;
        const Real az0 = (Real)sz / wlS * cszz, az1 = (Real)(sz + 1) / wlS * cszz;
        for (int k = 0; k < nOff; ++k) {
          const Real bx0 = offHx[k] * cszx, bx1 = (offHx[k] + 1) * cszx;
          const Real by0 = offHy[k] * cszy, by1 = (offHy[k] + 1) * cszy;
          const Real bz0 = offHz[k] * cszz, bz1 = (offHz[k] + 1) * cszz;
          rmn[k] = axisGap(ax0, ax1, bx0, bx1) + axisGap(ay0, ay1, by0, by1) +
                   axisGap(az0, az1, bz0, bz1);
          idx[k] = k;
        }
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return rmn[a] < rmn[b]; });
        for (int g = 0; g < nOff; ++g) {
          const int k = idx[g];
          const size_t slot = (size_t)p * nOff + g;
          hOff(slot) = (offHx[k] + kWlOffBias) | ((offHy[k] + kWlOffBias) << 8) |
                       ((offHz[k] + kWlOffBias) << 16);
          hRmin(slot) = rmn[k];
        }
      }
  Kokkos::deep_copy(wlOff, hOff);
  Kokkos::deep_copy(wlRmin, hRmin);
}
}  // namespace detail

/// `grid` with the largest window that has a meaning: for every seed all seeds within half the
/// shortest box length plus one grid cell, each at its nearest image. On an axis with few grid
/// cells that is every cell of the axis; an even number of them gives the cell opposite the seed
/// twice, once per side. So a cell built with it either is right or reaches beyond half the box,
/// where the nearest image is not enough (kReachExceeded). The worklist is that of `grid` and then
/// the offsets it lacks: a cell that needs none of these comes out as with `grid`, bit for bit.
/// `wlc` (optional) as in buildTessGrid.
template <class Real>
TessGrid<Real> wholeBoxWindow(TessGrid<Real> grid, WorklistCache<Real>* wlc = nullptr) {
  using peclet::core::MemSpace;
  const Real csz[3] = {grid.Lx / grid.dimx, grid.Ly / grid.dimy, grid.Lz / grid.dimz};
  grid.windowCut = false;
  grid.coverage = Real(0.5) * std::min({grid.Lx, grid.Ly, grid.Lz}) + grid.minCsz;
  if (wlc && wlc->wholeBox.load(grid, csz))
    return grid;
  const auto gap = [](int d) { return std::max(0, std::abs(d) - 1); };
  const Real reachSq = grid.coverage * grid.coverage;
  std::vector<int> offHx, offHy, offHz;
  for (int dz = -(grid.dimz / 2); dz <= grid.dimz / 2; ++dz)
    for (int dy = -(grid.dimy / 2); dy <= grid.dimy / 2; ++dy)
      for (int dx = -(grid.dimx / 2); dx <= grid.dimx / 2; ++dx) {
        const int ex = gap(dx), ey = gap(dy), ez = gap(dz);
        const Real x = ex * csz[0], y = ey * csz[1], z = ez * csz[2];
        const bool listed = grid.nOff > 0 && ex * ex + ey * ey + ez * ez <= grid.sw * grid.sw;
        if (listed || x * x + y * y + z * z > reachSq)
          continue;
        offHx.push_back(dx);
        offHy.push_back(dy);
        offHz.push_back(dz);
      }
  Kokkos::View<int*, MemSpace> restOff;
  Kokkos::View<Real*, MemSpace> restRmin;
  detail::presortWorklist(csz, offHx, offHy, offHz, restOff, restRmin);
  const int first = grid.nOff, all = first + (int)offHx.size();
  const size_t size = (size_t)kWorklistSub * kWorklistSub * kWorklistSub * all;
  Kokkos::View<int*, MemSpace> wlOff("wlOff", size);
  Kokkos::View<Real*, MemSpace> wlRmin("wlRmin", size);
  const auto off = grid.wlOff;
  const auto rmin = grid.wlRmin;
  Kokkos::parallel_for(
      "tess.wholeBoxWindow", Kokkos::RangePolicy<peclet::core::ExecSpace>(0, size),
      KOKKOS_LAMBDA(const size_t s) {
        const size_t sub = s / all, g = s % all;
        const bool listed = g < (size_t)first;
        const size_t from = listed ? sub * first + g : sub * (all - first) + g - first;
        wlOff(s) = listed ? off(from) : restOff(from);
        wlRmin(s) = listed ? rmin(from) : restRmin(from);
      });
  grid.wlOff = wlOff;
  grid.wlRmin = wlRmin;
  grid.nOff = all;
  grid.nOffFirst = first;
  if (wlc)
    wlc->wholeBox.store(grid, csz);
  return grid;
}

/**
 * Build the counting-sort grid + worklist for the Voronoi gather (the first half of the old
 * buildTessellation, unchanged). `Weighted` only affects the grid density (Power keeps 1 seed/cell;
 * unweighted host uses 2/cell for cache locality). See buildTessellation for the argument
 * semantics. `wlc` (optional) reuses/fills the step-invariant worklist table across calls (E3);
 * nullptr rebuilds it every call (the original behaviour, byte-for-byte).
 */
template <class Real, bool Weighted>
TessGrid<Real> buildTessGrid(const Kokkos::View<Real*, peclet::core::MemSpace>& posFlat,
                             const Kokkos::View<Real*, peclet::core::MemSpace>& weight, int N,
                             const Real L[3], int sw = kSearchWindow, int densityCount = -1,
                             Kokkos::View<long*, peclet::core::MemSpace> gid = {},
                             WorklistCache<Real>* wlc = nullptr) {
  using peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  TessGrid<Real> grid;
  grid.N = N;
  grid.sw = sw;
  // Optional global ids: skip a candidate sharing the cell's own id (periodic self-image).
  const bool haveGid = gid.extent(0) == static_cast<size_t>(N);
  grid.haveGid = haveGid;

  // --- grid dimensions: ~kSeedsPerCell seeds per cell ---
  // A coarser grid than 1 seed/cell makes the neighbour gather touch fewer, denser
  // grid cells whose seeds are contiguous in the grid-sorted arrays — far fewer
  // scattered cellStart/posSorted lookups (the gather is memory-latency bound, the
  // dominant serial cost; voro++ packs ~8 particles/block for the same reason). ~2/cell
  // measured the best correct trade-off (coarser over-gathers per cell). The expanding
  // search + the `sw` cap keep cells complete regardless. This is a HOST (CPU) win
  // only: on a GPU the gather is bandwidth/latency-hidden, not cache-bound, so a coarser
  // grid just adds per-thread candidate work — GPUs keep 1/cell. Power also keeps 1/cell
  // (its no-early-out full-sphere gather would blow past MAXCAND at 2/cell).
  constexpr bool kHostBackend = Kokkos::SpaceAccessibility<Kokkos::HostSpace, MemSpace>::accessible;
  constexpr Real kSeedsPerCell = (!Weighted && kHostBackend) ? Real(2) : Real(1);
  const int dens = densityCount > 0 ? densityCount : N;
  const Real vol = L[0] * L[1] * L[2];
  const Real spacing = std::cbrt(kSeedsPerCell * vol / Real(dens > 0 ? dens : 1));
  int dim[3];
  Real csz[3], invcsz[3];
  for (int k = 0; k < 3; ++k) {
    dim[k] = (int)Kokkos::floor(L[k] / spacing);
    if (dim[k] < 1)
      dim[k] = 1;
    csz[k] = L[k] / dim[k];
    invcsz[k] = Real(1) / csz[k];
  }
  const int dimx = dim[0], dimy = dim[1], dimz = dim[2];
  // The periodic search window must not wrap onto itself: the offset shell reaches sw + 1 cells
  // each way, so 2(sw + 1) + 1 ≤ min dim (a too-large sw on a small seed set — the pore-mesh
  // optimiser's default sw = 6 on ~500 seeds — read out of the grid and segfaulted).
  const int minDim = std::min({dimx, dimy, dimz});
  {
    const int swMax = std::max(1, (minDim - 1) / 2 - 1);
    grid.windowCut = sw > swMax;
    if (sw > swMax)
      sw = swMax;
    grid.sw = sw;
  }
  const int ncell = dimx * dimy * dimz;

  // Morton (Z-order) cell indexing clusters each cell's spatial neighbourhood in memory.
  // GPU ONLY: the spatial order improves the gather's memory coalescing (measured +2.5%
  // pure / +18% with force geometry on an RTX 5080), and the per-cell encode is hidden by
  // spare ALU. On the CPU it is a net loss — the encode in the hot gather loop is not
  // hidden and the ~2-seeds/cell density already supplies the cache locality — so the CPU
  // keeps the compact linear index. Morton needs a power-of-two-padded range (2^mbits per
  // axis); also fall back to linear if that padding would inflate the cell array too much
  // (very rectangular boxes / huge grids).
  int mbits = 1;
  {
    int md = dimx > dimy ? dimx : dimy;
    md = md > dimz ? md : dimz;
    while ((1 << mbits) < md)
      ++mbits;
  }
  const size_t mortonNcell = (size_t)1 << (3 * mbits);
  const bool useMorton = !kHostBackend && mortonNcell <= (size_t)8 * (size_t)ncell;
  const int ncellEff = useMorton ? (int)mortonNcell : ncell;

  const Real Lx = L[0], Ly = L[1], Lz = L[2];
  const Real icx = invcsz[0], icy = invcsz[1], icz = invcsz[2];
  Real minCsz = csz[0] < csz[1] ? csz[0] : csz[1];
  minCsz = minCsz < csz[2] ? minCsz : csz[2];
  grid.icx = icx;
  grid.icy = icy;
  grid.icz = icz;
  grid.Lx = Lx;
  grid.Ly = Ly;
  grid.Lz = Lz;
  grid.minCsz = minCsz;
  grid.coverage = Real(sw) * minCsz;
  grid.dimx = dimx;
  grid.dimy = dimy;
  grid.dimz = dimz;
  grid.useMorton = useMorton;

  // --- counting sort: bin seeds into grid cells (Morton- or linear-indexed) ---
  Kokkos::View<int*, MemSpace> cellOf("cellOf", N);
  Kokkos::View<int*, MemSpace> counts("counts", ncellEff + 1);
  Kokkos::deep_copy(counts, 0);
  Kokkos::parallel_for(
      "tess.bin", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        int gx = (int)Kokkos::floor(posFlat(3 * i + 0) * icx);
        int gy = (int)Kokkos::floor(posFlat(3 * i + 1) * icy);
        int gz = (int)Kokkos::floor(posFlat(3 * i + 2) * icz);
        gx = ((gx % dimx) + dimx) % dimx;
        gy = ((gy % dimy) + dimy) % dimy;
        gz = ((gz % dimz) + dimz) % dimz;
        int c = useMorton ? morton3(gx, gy, gz) : (gx + gy * dimx + gz * dimx * dimy);
        cellOf(i) = c;
        Kokkos::atomic_inc(&counts(c));
      });

  Kokkos::View<int*, MemSpace> cellStart("cellStart", ncellEff + 1);
  Kokkos::parallel_scan(
      "tess.scan", Kokkos::RangePolicy<Exec>(0, ncellEff + 1),
      KOKKOS_LAMBDA(const int c, int& acc, const bool fin) {
        int v = (c < ncellEff) ? counts(c) : 0;
        if (fin)
          cellStart(c) = acc;
        acc += v;
      });

  Kokkos::View<int*, MemSpace> cursor("cursor", ncellEff);
  Kokkos::parallel_for(
      "tess.cursor", Kokkos::RangePolicy<Exec>(0, ncellEff),
      KOKKOS_LAMBDA(const int c) { cursor(c) = cellStart(c); });
  Kokkos::View<int*, MemSpace> binned("binned", N);
  Kokkos::parallel_for(
      "tess.scatter", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        int slot = Kokkos::atomic_fetch_add(&cursor(cellOf(i)), 1);
        binned(slot) = i;
      });
  // The atomic scatter leaves each bin in thread-arrival order, and the build visits candidates
  // in bin order (clip order, facet order, rounding), so a threaded build differed run to run.
  // Sort each bin ascending — the serial scatter's order, so a 1-thread build is unchanged.
  // Bins hold ~2 seeds: an insertion sort per bin.
  Kokkos::parallel_for(
      "tess.binSort", Kokkos::RangePolicy<Exec>(0, ncellEff), KOKKOS_LAMBDA(const int c) {
        const int b = cellStart(c), e = cellStart(c + 1);
        for (int s = b + 1; s < e; ++s) {
          const int v = binned(s);
          int t = s - 1;
          for (; t >= b && binned(t) > v; --t)
            binned(t + 1) = binned(t);
          binned(t + 1) = v;
        }
      });

  // Reorder seed data into grid (binned) order. The build then gathers neighbours
  // from contiguous memory instead of chasing scattered original indices through
  // posFlat — the large-N cache-locality win (voro++ processes points block-by-block
  // for the same reason). Outputs are still written back to the original cell index
  // (= binned(p)), so the cell i == particle i contract is unchanged. `slotOf` records
  // the inverse map so the subset gather can address cells by their ORIGINAL index.
  using Kokkos::view_alloc;
  using Kokkos::WithoutInitializing;
  Kokkos::View<Real*, MemSpace> posSorted(view_alloc(std::string("posSorted"), WithoutInitializing),
                                          (size_t)N * 3);
  Kokkos::View<int*, MemSpace> slotOf(view_alloc(std::string("slotOf"), WithoutInitializing), N);
  Kokkos::View<gid_t*, MemSpace> gidSorted(
      view_alloc(std::string("gidSorted"), WithoutInitializing), haveGid ? N : 0);
  Kokkos::View<Real*, MemSpace> wSorted(view_alloc(std::string("wSorted"), WithoutInitializing),
                                        Weighted ? N : 0);
  {
    const bool haveGidL = haveGid;
    Kokkos::parallel_for(
        "tess.reorder", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int p) {
          int o = binned(p);
          slotOf(o) = p;
          posSorted(3 * p + 0) = posFlat(3 * o + 0);
          posSorted(3 * p + 1) = posFlat(3 * o + 1);
          posSorted(3 * p + 2) = posFlat(3 * o + 2);
          if (haveGidL)
            gidSorted(p) = gid(o);
          if (Weighted)
            wSorted(p) = weight(o);
        });
  }
  grid.binned = binned;
  grid.slotOf = slotOf;
  grid.posSorted = posSorted;
  grid.gidSorted = gidSorted;
  grid.wSorted = wSorted;
  grid.cellStart = cellStart;

  grid.wlS = kWorklistSub;
  if (minDim == 1)  // even a window of one cell each way wraps twice
    return wholeBoxWindow(grid, wlc);

  // --- per-sub-position worklist (computed once) ---
  // The (dx,dy,dz) grid offsets inside the coverage sphere (nearest-corner dist^2 <= sw^2). For
  // the wlS^3 sub-region a seed lands in, they are sorted by nearest-corner dist^2 (wlRmin,
  // absolute) and packed (kWlOffBias). The Voronoi build walks this presorted list and breaks
  // once wlRmin exceeds the security radius (4*rSqMax) — a table lookup, no per-block geometry.
  // E3: the worklist table is a pure function of (grid dims, sw, cell sizes). If the cache already
  // holds it for this key, reuse the device Views and skip the host sort + two H2D copies entirely.
  if (wlc && wlc->window.load(grid, csz))
    return grid;
  std::vector<int> offHx, offHy, offHz;
  {
    const int swInit = sw < 2 ? sw : 2;
    const int sw2 = sw * sw;
    for (int swl = swInit; swl <= sw; ++swl) {
      const int lo2 = (swl == swInit) ? -1 : (swl - 1) * (swl - 1);
      const int hi2 = swl * swl;
      for (int dz = -(swl + 1); dz <= swl + 1; ++dz) {
        const int ez = dz < -1 ? -dz - 1 : (dz > 1 ? dz - 1 : 0);
        for (int dy = -(swl + 1); dy <= swl + 1; ++dy) {
          const int ey = dy < -1 ? -dy - 1 : (dy > 1 ? dy - 1 : 0);
          for (int dx = -(swl + 1); dx <= swl + 1; ++dx) {
            const int ex = dx < -1 ? -dx - 1 : (dx > 1 ? dx - 1 : 0);
            const int d2 = ex * ex + ey * ey + ez * ez;
            if (d2 <= lo2 || d2 > hi2 || d2 > sw2)
              continue;
            offHx.push_back(dx);
            offHy.push_back(dy);
            offHz.push_back(dz);
          }
        }
      }
    }
  }
  grid.nOff = grid.nOffFirst = (int)offHx.size();
  detail::presortWorklist(csz, offHx, offHy, offHz, grid.wlOff, grid.wlRmin);
  if (wlc)  // populate the cache for subsequent same-key calls (E3)
    wlc->window.store(grid, csz);
  return grid;
}

}  // namespace peclet::voro

#endif  // PECLET_VORO_TESS_GRID_HPP
