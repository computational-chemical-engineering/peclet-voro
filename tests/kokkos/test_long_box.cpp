/**
 * @file test_long_box.cpp
 * \brief A moved and repaired tessellation against a cold build in boxes that are not cubes, with
 * and without weights. The repair and reevalPublish take the nearest image of a neighbor on every
 * axis with the length of that axis; with one length for all three the planes across the other
 * boundaries are wrong, the repair flags half of the cells and the published faces do not close.
 *
 * Per box a jittered lattice (0.3 h, the scene of the moving-grid tests) of about 4100 points: one
 * step of 1e-4 h, then five of 0.02 h per component. After each step, against a cold build at the
 * same points: volumes to 1e-12 h³, the same neighbors, the area vectors of a cell sum to 0 within
 * 1e-13 h² (reevalPublish), Σ V = the box within 1e-12. The connectors are the nearest images.
 * buildPolyMesh (without weights) gives the same volumes.
 * The repair's cost: twenty steps of 1e-4 h of 16000 random points flag in all at most 1.5 times
 * the cells of the cube. (Random points have near-degenerate vertices, where a repaired and a cold
 * cell may differ by a facet of no area, in a cube too.)
 *
 * The geometry is compared at a certificate tolerance of 1e-9 h, the flags at the usual 1e-4 h. At
 * 1e-4 h a repaired cell may keep a facet that is out of place by less than that, in a cube too:
 * the sum of the area vectors is then up to 1e-4 h². `--tolerance F` runs the geometry at F h.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <Kokkos_Core.hpp>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "peclet/voro/fv/polymesh.hpp"
#include "peclet/voro/reeval_tessellation.hpp"
#include "peclet/voro/repair.hpp"

namespace {

using Real = double;
using DV = Kokkos::View<Real*, peclet::core::MemSpace>;
constexpr int kP = peclet::voro::kMaxPlanes, kT = peclet::voro::kMaxTriangles;
constexpr int kRandom = 16000, kFlagSteps = 20;
double g_tolerance = 1e-9;  // of the compared geometry, in h

DV up(const std::vector<Real>& a, const char* name) {
  DV v(name, a.size());
  Kokkos::deep_copy(v, Kokkos::View<const Real*, Kokkos::HostSpace>(a.data(), a.size()));
  return v;
}
template <class V>
auto host(const V& v) {
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
}

/// The neighbors over faces of every cell, from the stored topology alone.
template <class Store>
std::vector<std::set<int>> neighborsOf(const Store& store, int N) {
  const auto np = host(store.np), nt = host(store.nt), nbr = host(store.pnbr);
  const auto tri = host(store.tri);
  std::vector<std::set<int>> out(N);
  for (int i = 0; i < N; ++i) {
    std::vector<int> corners(kP, 0);
    for (int t = 0; t < nt(i); ++t) {
      const unsigned w = tri((std::size_t)i * kT + t);
      if ((w >> 24) & 1u)
        for (int s : {0, 8, 16})
          ++corners[(w >> s) & 0xffu];
    }
    for (int k = 0; k < np(i); ++k)
      if (corners[k] >= 3)
        out[i].insert(k < 6 ? -1 - k : nbr((std::size_t)i * kP + k));
  }
  return out;
}

/// x += amplitude · (normal deviates), wrapped into the box.
void shake(std::vector<Real>& x, const Real L[3], Real amplitude, std::mt19937_64& rng) {
  std::normal_distribution<Real> G(0, 1);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] += amplitude * G(rng);
    x[i] -= L[i % 3] * std::floor(x[i] / L[i % 3]);
  }
}
std::vector<Real> weights(int N, bool weighted, Real h, std::mt19937_64& rng) {
  std::uniform_real_distribution<Real> U(0, 1);
  std::vector<Real> w(weighted ? N : 0);
  for (auto& v : w)
    v = 0.15 * h * h * U(rng);
  return w;
}
template <class Engine>
void start(Engine& e, const std::vector<Real>& x, const DV& weight, const Real L[3], Real h,
           Real tolerance) {
  e.alloc((int)(x.size() / 3), L, tolerance * h, 0.25 * h);
  if (weight.extent(0) > 0)
    e.setWeights(weight);
  e.rebuild(up(x, "x"));
}
template <bool Weighted>
using EngineOf = peclet::voro::MovingTessellation<Real, kP, kT, Weighted>;

/// Cells flagged by `kFlagSteps` steps of 1e-4 h.
template <bool Weighted>
long flaggedIn(const Real L[3]) {
  const Real h = std::cbrt(L[0] * L[1] * L[2] / kRandom);
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<Real> U(0, 1);
  std::vector<Real> x(3 * kRandom);
  for (int i = 0; i < 3 * kRandom; ++i)
    x[i] = L[i % 3] * U(rng);
  EngineOf<Weighted> moved;
  start(moved, x, up(weights(kRandom, Weighted, h, rng), "w"), L, h, 1e-4);
  long flagged = 0;
  for (int step = 0; step < kFlagSteps; ++step) {
    shake(x, L, 1e-4 * h, rng);
    flagged += moved.step(up(x, "x")).pass1Raw;
  }
  return flagged;
}

struct Worst {
  long neighbors = 0;
  double volume = 0, closure = 0, sum = 0, connector = 0, polymesh = 0;
};

template <bool Weighted>
Worst runBox(const Real L[3], const int n[3]) {
  using Engine = EngineOf<Weighted>;
  const int N = n[0] * n[1] * n[2];
  const Real box = L[0] * L[1] * L[2], h = L[0] / n[0];
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<Real> U(-1, 1);
  std::vector<Real> x(3 * N);
  for (int i = 0; i < N; ++i) {
    const int ijk[3] = {i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])};
    for (int d = 0; d < 3; ++d)
      x[3 * i + d] = (ijk[d] + 0.5 + 0.3 * U(rng)) * h;
  }
  const DV weight = up(weights(N, Weighted, h, rng), "w");
  Engine moved;
  start(moved, x, weight, L, h, g_tolerance);
  Worst r;
  for (int step = 0; step < 6; ++step) {
    shake(x, L, (step == 0 ? 1e-4 : 0.02) * h, rng);
    const DV pos = up(x, "x");
    moved.step(pos);
    Engine cold;
    start(cold, x, weight, L, h, g_tolerance);
    const auto V = host(moved.vol), V0 = host(cold.vol);
    double sum = 0;
    for (int i = 0; i < N; ++i) {
      r.volume = std::max(r.volume, std::fabs(V(i) - V0(i)) / (h * h * h));
      sum += V(i);
    }
    r.sum = std::max(r.sum, std::fabs(sum / box - 1));
    const auto a = neighborsOf(moved.store, N), b = neighborsOf(cold.store, N);
    for (int i = 0; i < N; ++i)
      r.neighbors += a[i] == b[i] ? 0 : 1;
    using Policy = typename Engine::PlanePolicy;
    const auto view = peclet::voro::reevalPublish<Real, kP, kT, Policy>(
        moved.store, pos, moved.vol, N, L, {}, {}, false, false, weight);
    const auto first = host(view.cellFacetOffset), count = host(view.cellFacetCount);
    const auto nbr = host(view.facetNeighbor);
    const auto area = host(view.facetArea), conn = host(view.facetConnVec);
    for (int i = 0; i < N; ++i) {
      double s[3] = {};
      for (int g = (int)first(i); g < (int)first(i) + count(i); ++g)
        for (int d = 0; d < 3; ++d) {
          s[d] += area(3 * g + d);
          if (nbr(g) < 0)
            continue;
          double c = x[3 * nbr(g) + d] - x[3 * i + d];
          c -= L[d] * std::round(c / L[d]);
          r.connector = std::max(r.connector, std::fabs(conn(3 * g + d) - c) / h);
        }
      for (const double q : s)
        r.closure = std::max(r.closure, std::fabs(q) / (h * h));
    }
    if (!Weighted) {
      const auto mesh = peclet::voro::fv::buildPolyMesh<Real>(moved.store, pos, N, L);
      for (int i = 0; i < N; ++i)
        r.polymesh = std::max(r.polymesh, std::fabs(mesh.cellVolume[i] - V0(i)) / (h * h * h));
    }
  }
  return r;
}

template <bool Weighted>
int runBoxes() {
  int bad = 0;
  long cube = 0;
  struct Box {
    Real L[3];
    int n[3];
  };
  for (const Box& b :
       {Box{{1, 1, 1}, {16, 16, 16}}, Box{{2, 1, 1}, {26, 13, 13}}, Box{{1, 2, 1}, {13, 26, 13}},
        Box{{1, 1, 0.5}, {20, 20, 10}}, Box{{1, 3, 2}, {9, 27, 18}}}) {
    const Real* L = b.L;
    const Worst r = runBox<Weighted>(L, b.n);
    const long flagged = flaggedIn<Weighted>(L);
    cube = cube ? cube : flagged;
    const bool ok = r.volume <= 1e-12 && r.neighbors == 0 && r.closure <= 1e-13 && r.sum <= 1e-12 &&
                    r.connector <= 1e-12 && r.polymesh <= 1e-12 && flagged <= 1.5 * cube;
    bad += ok ? 0 : 1;
    std::printf(
        "BOX %gx%gx%g weighted=%d %s dV/h3=%.1e otherNeighbors=%ld closure/h2=%.1e sum=%.1e "
        "connector=%.1e polymesh=%.1e flagged=%ld (cube %ld)\n",
        L[0], L[1], L[2], (int)Weighted, ok ? "PASS" : "FAIL", r.volume, r.neighbors, r.closure,
        r.sum, r.connector, r.polymesh, flagged, cube);
  }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  if (argc > 2 && std::string(argv[1]) == "--tolerance")
    g_tolerance = std::atof(argv[2]);
  int bad = 0;
  bad += runBoxes<false>();
  bad += runBoxes<true>();
  std::printf("RESULT long_box verdict=%s\n", bad ? "FAIL" : "PASS");
  Kokkos::finalize();
  return bad ? 1 : 0;
}
