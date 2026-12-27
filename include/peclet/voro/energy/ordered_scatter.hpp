/**
 * @file energy/ordered_scatter.hpp
 * \brief Sums of facet contributions whose result does not depend on the thread schedule.
 *
 * An energy term gives each facet f = (i -> j) a contribution to the neighbor cell j and each cell
 * i one to itself. Adding them to the force with atomics adds them in the order the threads happen
 * to arrive, so the last digits of the force changed from run to run (GPU) and with the number of
 * threads (host). Here a term RECORDS its contributions (one slot per facet, one per cell) and
 * `addTo` lets every cell add its own: the facets that point at it in ascending facet order, with
 * its self contribution between those of the cells before and after it. That is the order of the
 * serial loop over the cells, so the result equals the one-thread atomic scatter bit for bit.
 *
 * The published facets are in cell order (facetBegin ascends with the cell), which is what makes
 * "ascending facet" the serial order.
 */
#ifndef PECLET_VORO_ENERGY_ORDERED_SCATTER_HPP
#define PECLET_VORO_ENERGY_ORDERED_SCATTER_HPP

#include <Kokkos_Core.hpp>
#include <string>

#include "peclet/core/common/view.hpp"
#include "peclet/voro/tessellation_view.hpp"

namespace peclet::voro::energy {

/// The facets that point AT each cell: row j holds, ascending, every facet f with facetNbr(f) == j.
/// (Not the reciprocal map: a facet near the certificate tolerance may be published by one of its
/// two cells only, and its contribution must not be lost.)
struct IncomingFacets {
  Kokkos::View<int*, peclet::core::MemSpace> offset;  // row j: [offset(j), offset(j + 1))
  Kokkos::View<int*, peclet::core::MemSpace> facet;
};

template <class Real>
IncomingFacets buildIncomingFacets(const TessellationView<Real>& view) {
  using Exec = peclet::core::ExecSpace;
  const int N = view.numCells();
  // off(j + 1) is the write cursor of row j: it starts at the row's begin and ends at its end,
  // which is the begin of row j + 1 (hence one spare entry for the counts).
  Kokkos::View<int*, peclet::core::MemSpace> off("incoming.offset",
                                                 static_cast<std::size_t>(N) + 2);
  Kokkos::View<int*, peclet::core::MemSpace> facet(
      Kokkos::view_alloc(std::string("incoming.facet"), Kokkos::WithoutInitializing),
      view.numFacets());
  Kokkos::parallel_for(
      "incoming.count", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        for (int f = view.facetBegin(i); f < view.facetEnd(i); ++f) {
          const gid_t j = view.facetNbr(f);
          if (j >= 0 && j < N)
            Kokkos::atomic_inc(&off(j + 2));
        }
      });
  Kokkos::parallel_scan(
      "incoming.scan", Kokkos::RangePolicy<Exec>(0, N + 2),
      KOKKOS_LAMBDA(const int j, int& sum, const bool last) {
        sum += off(j);
        if (last)
          off(j) = sum;
      });
  Kokkos::parallel_for(
      "incoming.fill", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int i) {
        for (int f = view.facetBegin(i); f < view.facetEnd(i); ++f) {
          const gid_t j = view.facetNbr(f);
          if (j >= 0 && j < N)
            facet(Kokkos::atomic_fetch_inc(&off(j + 1))) = f;
        }
      });
  // The atomic cursor filled the rows in arrival order: sort each (about 15 entries).
  Kokkos::parallel_for(
      "incoming.sort", Kokkos::RangePolicy<Exec>(0, N), KOKKOS_LAMBDA(const int j) {
        const int b = off(j), e = off(j + 1);
        for (int k = b + 1; k < e; ++k) {
          const int f = facet(k);
          int m = k;
          for (; m > b && facet(m - 1) > f; --m)
            facet(m) = facet(m - 1);
          facet(m) = f;
        }
      });
  return {off, facet};
}

/// A reduction on a device sums in a tree fixed by the range, the same in every run; on the host
/// its partial sums follow the thread count. So on the host the energies are recorded as well, and
/// `orderedEnergy` adds the record in index order: the one-thread sum at every thread count.
inline constexpr bool kRecordEnergy =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, peclet::core::MemSpace>::accessible;

/// The energy to return: the sum of `record` where energies are recorded, else `reduced`.
template <class Real>
Real orderedEnergy(const Kokkos::View<Real*, peclet::core::MemSpace>& record, Real reduced) {
  if constexpr (kRecordEnergy) {
    Kokkos::fence("energy.ordered");
    Real sum = 0;
    for (std::size_t k = 0; k < record.extent(0); ++k)
      sum += record(k);
    return sum;
  }
  return reduced;
}

/// The recorded contributions of ONE energy term (force and, under a weighted policy, dE/dw), and
/// the sums over them. Each term starts with `reset`; the incoming-facet rows are built once.
template <class Real>
class OrderedScatter {
  using RView = Kokkos::View<Real*, peclet::core::MemSpace>;
  using Exec = peclet::core::ExecSpace;

 public:
  OrderedScatter() = default;
  /// `weighted`: also record dE/dw.
  OrderedScatter(const TessellationView<Real>& view, bool weighted)
      : view_(view)
      , in_(buildIncomingFacets(view))
      , toNbr_(raw("scatter.toNbr", 3 * static_cast<std::size_t>(view.numFacets())))
      , toSelf_(raw("scatter.toSelf", 3 * static_cast<std::size_t>(view.numCells())))
      , energy_(raw("scatter.energy", kRecordEnergy ? view.numFacets() : 0))
      , toNbrW_(raw("scatter.toNbrW", weighted ? view.numFacets() : 0))
      , toSelfW_(raw("scatter.toSelfW", weighted ? view.numCells() : 0)) {}

  bool active() const { return toSelf_.extent(0) > 0; }

  /// Clear the record for the next term; `wallPart` gives it a second self contribution (the
  /// exact wall derivative, added directly after the first one).
  void reset(bool wallPart) {
    Kokkos::deep_copy(toNbr_, Real(0));
    Kokkos::deep_copy(toSelf_, Real(0));
    Kokkos::deep_copy(energy_, Real(0));
    Kokkos::deep_copy(toNbrW_, Real(0));
    Kokkos::deep_copy(toSelfW_, Real(0));
    toSelfWall_ = RView("scatter.toSelfWall", wallPart ? 3 * view_.numCells() : 0);
  }

  KOKKOS_INLINE_FUNCTION void toNeighbor(int f, const Real v[3], Real w) const {
    for (int c = 0; c < 3; ++c)
      toNbr_(3 * f + c) = v[c];
    if (toNbrW_.extent(0) > 0)
      toNbrW_(f) = w;
  }
  KOKKOS_INLINE_FUNCTION void toSelf(int i, const Real v[3], Real w) const {
    for (int c = 0; c < 3; ++c)
      toSelf_(3 * i + c) = v[c];
    if (toSelfW_.extent(0) > 0)
      toSelfW_(i) = w;
  }
  KOKKOS_INLINE_FUNCTION void toSelfWall(int i, int c, Real v) const { toSelfWall_(3 * i + c) = v; }
  KOKKOS_INLINE_FUNCTION void recordEnergy(int f, Real e) const {
    if (kRecordEnergy)
      energy_(f) = e;
  }

  /// Add the recorded contributions to `force` (3N) and, if it has a size, `forceW` (N).
  void addTo(const RView& force, const RView& forceW) const {
    const OrderedScatter s = *this;
    const bool weighted = forceW.extent(0) > 0 && toNbrW_.extent(0) > 0;
    Kokkos::parallel_for(
        "scatter.gather", Kokkos::RangePolicy<Exec>(0, view_.numCells()),
        KOKKOS_LAMBDA(const int j) {
          Real acc[3] = {force(3 * j), force(3 * j + 1), force(3 * j + 2)};
          Real accW = weighted ? forceW(j) : Real(0);
          const int end = s.in_.offset(j + 1), own = s.view_.facetEnd(j);
          int k = s.in_.offset(j);
          // the facets of the cells up to j (a cell can neighbor its own image), then j's self
          // contribution, then the facets of the cells after j
          for (; k < end && s.in_.facet(k) < own; ++k)
            s.addFacet(s.in_.facet(k), weighted, acc, accW);
          s.addSelf(j, weighted, acc, accW);
          for (; k < end; ++k)
            s.addFacet(s.in_.facet(k), weighted, acc, accW);
          for (int c = 0; c < 3; ++c)
            force(3 * j + c) = acc[c];
          if (weighted)
            forceW(j) = accW;
        });
  }

  /// The energy of the term, given what its kernel reduced.
  Real energy(Real reduced) const { return orderedEnergy<Real>(energy_, reduced); }

 private:
  static RView raw(const char* label, std::size_t n) {
    return RView(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), n);
  }
  KOKKOS_INLINE_FUNCTION void addFacet(int f, bool weighted, Real acc[3], Real& accW) const {
    for (int c = 0; c < 3; ++c)
      acc[c] += toNbr_(3 * f + c);
    if (weighted)
      accW += toNbrW_(f);
  }
  KOKKOS_INLINE_FUNCTION void addSelf(int j, bool weighted, Real acc[3], Real& accW) const {
    for (int c = 0; c < 3; ++c)
      acc[c] += toSelf_(3 * j + c);
    if (toSelfWall_.extent(0) > 0)
      for (int c = 0; c < 3; ++c)
        acc[c] += toSelfWall_(3 * j + c);
    if (weighted)
      accW += toSelfW_(j);
  }

  TessellationView<Real> view_;
  IncomingFacets in_;
  RView toNbr_, toSelf_, energy_;        // 3F, 3N, F
  RView toNbrW_, toSelfW_, toSelfWall_;  // F, N, 3N (empty when the term has none)
};

}  // namespace peclet::voro::energy

#endif  // PECLET_VORO_ENERGY_ORDERED_SCATTER_HPP
