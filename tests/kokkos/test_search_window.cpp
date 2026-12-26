/**
 * @file test_search_window.cpp
 * \brief Cold build and repair in periodic boxes with few cells of the search grid on an axis,
 * against the same points in the box repeated until each axis has at least 12 of them.
 *
 * The search window has to fit the box: below 11 grid cells on the shortest axis it is smaller than
 * asked for, below 7 it is one cell each way. A cell that reaches further is built again with all
 * seeds within half the box. Random points, with and without weights: volumes to
 * 1e-12 h³ and the same neighbors, except in cells that are marked kReachExceeded, whose reach is
 * more than half the box. Then `kSteps` steps of 0.02 h per component, with the same comparison.
 *
 * `--full`: six seeds per box instead of two, and the thin box also with 5 to 7 grid cells.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <random>
#include <set>
#include <vector>

#include "peclet/voro/repair.hpp"

namespace {

using Real = double;
using DV = Kokkos::View<Real*, peclet::core::MemSpace>;
constexpr int kP = peclet::voro::kMaxPlanes, kT = peclet::voro::kMaxTriangles;
constexpr int kGridCells = 12, kSteps = 3;
int g_seeds = 2, g_thinCells = 4;
constexpr bool kHost =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, peclet::core::MemSpace>::accessible;

DV up(const std::vector<Real>& a, const char* name) {
  DV v(name, a.size());
  Kokkos::deep_copy(v, Kokkos::View<const Real*, Kokkos::HostSpace>(a.data(), a.size()));
  return v;
}
template <class V>
auto host(const V& v) {
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
}

/// Seeds per cell of the search grid (buildTessGrid).
constexpr double seedsPerCell(bool weighted) {
  return kHost && !weighted ? 2 : 1;
}
/// Cells of the search grid on an axis of length `L` at a volume `v` per point.
int gridCells(double L, double v, bool weighted) {
  return std::max(1, (int)std::floor(L / std::cbrt(seedsPerCell(weighted) * v)));
}

/// The volume, the neighbors over faces (sorted, modulo N) and the status of the first N cells.
struct Cells {
  std::vector<Real> volume;
  std::vector<std::vector<int>> neighbors;
  std::vector<int> status;
  int incomplete = 0;
};
template <class Engine>
Cells read(const Engine& e, int N) {
  const auto np = host(e.store.np), nt = host(e.store.nt), nbr = host(e.store.pnbr);
  const auto tri = host(e.store.tri);
  const auto V = host(e.vol);
  const auto status = host(e.lastStatus);
  Cells c;
  c.volume.assign(V.data(), V.data() + N);
  c.status.assign(status.data(), status.data() + N);
  c.neighbors.resize(N);
  for (int i = 0; i < N; ++i) {
    c.incomplete += (status(i) & peclet::voro::kIncomplete) ? 1 : 0;
    std::vector<int> corners(kP, 0);
    for (int t = 0; t < nt(i); ++t) {
      const unsigned w = tri((std::size_t)i * kT + t);
      if ((w >> 24) & 1u)
        for (int s : {0, 8, 16})
          ++corners[(w >> s) & 0xffu];
    }
    for (int k = 0; k < np(i); ++k)
      if (corners[k] >= 3)
        c.neighbors[i].push_back(k < 6 ? -1 - k : nbr((std::size_t)i * kP + k) % N);
    std::sort(c.neighbors[i].begin(), c.neighbors[i].end());
  }
  return c;
}

template <bool Weighted>
using EngineOf = peclet::voro::MovingTessellation<Real, kP, kT, Weighted>;

template <bool Weighted>
void start(EngineOf<Weighted>& e, const std::vector<Real>& x, const std::vector<Real>& w,
           const Real L[3], Real h, int window = peclet::voro::kSearchWindow) {
  e.alloc((int)(x.size() / 3), L, 1e-9 * h, 0.25 * h, window);
  if (Weighted)
    e.setWeights(up(w, "w"));
  e.rebuild(up(x, "x"));
}

/// The cells of the points in the box repeated to at least 12 grid cells per axis; if a cell of the
/// first copy reaches beyond the usual window there, to at least 20 with a window of 8.
template <bool Weighted>
Cells reference(const std::vector<Real>& x, const std::vector<Real>& w, const Real L[3], Real h) {
  const int N = (int)(x.size() / 3);
  for (const int window : {peclet::voro::kSearchWindow, 8}) {
    const int atLeast = std::max(kGridCells, 2 * window + 4);
    int copies[3];
    Real big[3];
    for (int d = 0; d < 3; ++d) {
      const int cells = gridCells(L[d], h * h * h, Weighted);
      copies[d] = (atLeast + cells - 1) / cells;
      big[d] = copies[d] * L[d];
    }
    std::vector<Real> X, W;
    for (int c = 0; c < copies[0]; ++c)
      for (int b = 0; b < copies[1]; ++b)
        for (int a = 0; a < copies[2]; ++a) {
          for (int i = 0; i < N; ++i)
            for (int d = 0; d < 3; ++d)
              X.push_back(x[3 * i + d] + (d == 0 ? c : d == 1 ? b : a) * L[d]);
          W.insert(W.end(), w.begin(), w.end());
        }
    EngineOf<Weighted> e;
    start(e, X, W, big, h, window);
    const Cells r = read(e, N);
    if (r.incomplete == 0 || window == 8)
      return r;
  }
  return {};
}

struct Result {
  long wrong = 0;      // cells that differ and are not marked
  long marked = 0;     // cells whose reach is more than half the box
  long boxes = 0;      // runs with a wrong cell
  double volume = 0;   // largest difference of a cell that is not marked, in h³
  double sum = 0;      // largest |Σ V / box − 1| of the runs without a marked cell
  long reference = 0;  // cells compared with an incomplete one of the reference (must be 0)
  void add(const Cells& a, const Cells& r, double box, double h3) {
    long wrongHere = 0, markedHere = 0;
    double total = 0;
    for (std::size_t i = 0; i < a.volume.size(); ++i) {
      total += a.volume[i];
      if (a.status[i] & peclet::voro::kReachExceeded) {
        ++markedHere;
        continue;
      }
      reference += (r.status[i] & peclet::voro::kIncomplete) ? 1 : 0;
      const double dV = std::fabs(a.volume[i] - r.volume[i]) / h3;
      volume = std::max(volume, dV);
      wrongHere += dV > 1e-12 || a.neighbors[i] != r.neighbors[i] ? 1 : 0;
    }
    wrong += wrongHere;
    boxes += wrongHere > 0 ? 1 : 0;
    marked += markedHere;
    if (markedHere == 0)
      sum = std::max(sum, std::fabs(total / box - 1));
  }
  bool ok() const { return wrong == 0 && reference == 0 && sum <= 1e-12; }
};

template <bool Weighted>
int runBox(const Real L[3], int N) {
  const double box = L[0] * L[1] * L[2], h = std::cbrt(box / N);
  Result cold, moved;
  for (int seed = 0; seed < g_seeds; ++seed) {
    std::mt19937_64 rng(seed + 1);
    std::uniform_real_distribution<Real> U(0, 1);
    std::normal_distribution<Real> G(0, 1);
    std::vector<Real> x(3 * N), w(Weighted ? N : 0);
    for (int i = 0; i < 3 * N; ++i)
      x[i] = L[i % 3] * U(rng);
    for (auto& v : w)
      v = 0.15 * h * h * U(rng);
    EngineOf<Weighted> e;
    start(e, x, w, L, h);
    cold.add(read(e, N), reference<Weighted>(x, w, L, h), box, h * h * h);
    for (int step = 0; step < kSteps; ++step) {
      for (int i = 0; i < 3 * N; ++i) {
        x[i] += 0.02 * h * G(rng);
        x[i] -= L[i % 3] * std::floor(x[i] / L[i % 3]);
      }
      e.step(up(x, "x"));
    }
    moved.add(read(e, N), reference<Weighted>(x, w, L, h), box, h * h * h);
  }
  const bool ok = cold.ok() && moved.ok();
  std::printf(
      "BOX %gx%gx%g N=%d weighted=%d cells=%d,%d,%d %s wrongRuns=%ld/%d wrongCells=%ld "
      "dV/h3=%.1e sum=%.1e marked=%ld reference=%ld | moved: wrongCells=%ld dV/h3=%.1e sum=%.1e "
      "marked=%ld\n",
      L[0], L[1], L[2], N, (int)Weighted, gridCells(L[0], box / N, Weighted),
      gridCells(L[1], box / N, Weighted), gridCells(L[2], box / N, Weighted), ok ? "PASS" : "FAIL",
      cold.boxes, g_seeds, cold.wrong, cold.volume, cold.sum, cold.marked, cold.reference,
      moved.wrong, moved.volume, moved.sum, moved.marked);
  std::fflush(stdout);
  return ok ? 0 : 1;
}

/// The number of points for which the shortest axis has `cells` grid cells.
int pointsFor(const Real L[3], int cells, bool weighted) {
  const double side = std::min({L[0], L[1], L[2]}) / (cells + 0.5);
  return (int)std::lround(seedsPerCell(weighted) * L[0] * L[1] * L[2] / (side * side * side));
}

template <bool Weighted>
int runBoxes() {
  int bad = 0;
  struct Box {
    Real L[3];
    int N;
  };
  for (const Box& b :
       {Box{{1, 3, 2}, 4000}, Box{{1, 1, 1}, 450}, Box{{1, 1, 0.5}, 1000}, Box{{1, 1, 0.25}, 4000},
        Box{{1, 1, 1}, 200}, Box{{1, 1, 1}, 700}, Box{{1, 1, 1}, 40}})
    bad += runBox<Weighted>(b.L, b.N);
  const Real rod[3] = {4, 1, 1}, thin[3] = {1, 1, 0.1};
  for (int cells = 3; cells <= 7; ++cells)
    bad += runBox<Weighted>(rod, pointsFor(rod, cells, Weighted));
  for (int cells = 3; cells <= g_thinCells; ++cells)
    bad += runBox<Weighted>(thin, pointsFor(thin, cells, Weighted));
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  if (argc > 1 && std::strcmp(argv[1], "--full") == 0) {
    g_seeds = 6;
    g_thinCells = 7;
  }
  int bad = runBoxes<false>() + runBoxes<true>();
  // One layer of grid cells: every cell reaches beyond half the box, and must say so.
  const Real layer[3] = {1, 1, 0.02};
  bad += runBox<false>(layer, 2000) + runBox<true>(layer, 2000);
  std::printf("RESULT search_window verdict=%s\n", bad ? "FAIL" : "PASS");
  Kokkos::finalize();
  return bad ? 1 : 0;
}
