/**
 * @file test_wall_clip_capacity.cpp
 * @brief The SDF wall clip must not depend on the capacity of the cell it runs on.
 *
 * The pore cells of a two-sphere scene (the scene of python/test_voro.py::test_pore_cells, other
 * random numbers) are built in a device kernel at the production capacity (kMaxPlanes /
 * kMaxTriangles) and at the pore capacity (kPoreMaxPlanes / kPoreMaxTriangles), and compared with
 * cells built one by one on the host from all seeds. No cell comes near the smaller capacity, so
 * every volume must agree to 1e-9; ten runs at the pore capacity must agree bit for bit.
 *
 * What it guards: ConvexCell::copyFrom. With `saved = c; ...; c = saved;` in clipCellAgainstSdf
 * nvcc drops both copies at 128/256, the second pass of the clip starts from the clipped cell, and
 * every wall cell is wrong (113 of 813 cells, up to 29 % in volume).
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <random>
#include <utility>
#include <vector>

#include "peclet/core/common/view.hpp"
#include "peclet/voro/convex_cell.hpp"
#include "peclet/voro/params.hpp"
#include "peclet/voro/pore_cells.hpp"
#include "peclet/voro/sdf.hpp"

using Real = double;
using peclet::voro::kMaxPlanes;
using peclet::voro::kMaxTriangles;
using peclet::voro::kPoreMaxPlanes;
using peclet::voro::kPoreMaxTriangles;
using MemSpace = peclet::core::MemSpace;
using DeviceView = Kokkos::View<Real*, MemSpace>;

namespace {

constexpr Real kL = 1.0;
constexpr Real kCenters[6] = {0.3, 0.3, 0.3, 0.7, 0.7, 0.6};
constexpr Real kRadii[2] = {0.18, 0.2};

template <class Mem>
peclet::voro::SdfSpheres<Real, Mem> makeSpheres() {
  Kokkos::View<Real*, Mem> cen("cen", 6), rad("rad", 2);
  auto hc = Kokkos::create_mirror_view(cen);
  auto hr = Kokkos::create_mirror_view(rad);
  std::copy(kCenters, kCenters + 6, hc.data());
  std::copy(kRadii, kRadii + 2, hr.data());
  Kokkos::deep_copy(cen, hc);
  Kokkos::deep_copy(rad, hr);
  return {cen, rad, 2, kL};
}

/// Volumes and wall flags of all cells, indexed by seed (volume 0: no cell).
struct Cells {
  std::vector<Real> volume;
  std::vector<int> wall;
  long overflow = 0;
};

Cells hostCells(const std::vector<Real>& pos) {
  using Cell = peclet::voro::ConvexCell<Real, kPoreMaxPlanes, kPoreMaxTriangles>;
  const auto sdf = makeSpheres<Kokkos::HostSpace>();
  const int n = (int)pos.size() / 3;
  Cells out;
  out.volume.assign(n, 0);
  out.wall.assign(n, 0);
  const Real box[3] = {kL, kL, kL};
  std::vector<std::pair<Real, int>> order;
  std::vector<Real> rx(n), ry(n), rz(n);
  std::vector<int> ids(n);
  for (int i = 0; i < n; ++i) {
    order.clear();
    auto rel = [&](int j, int a) {
      const Real d = pos[3 * j + a] - pos[3 * i + a];
      return d - kL * std::round(d / kL);
    };
    for (int j = 0; j < n; ++j)
      if (j != i)
        order.emplace_back(rel(j, 0) * rel(j, 0) + rel(j, 1) * rel(j, 1) + rel(j, 2) * rel(j, 2),
                           j);
    std::sort(order.begin(), order.end());
    for (int k = 0; k < (int)order.size(); ++k) {
      ids[k] = order[k].second;
      rx[k] = rel(ids[k], 0);
      ry[k] = rel(ids[k], 1);
      rz[k] = rel(ids[k], 2);
    }
    Cell c;
    peclet::voro::buildConvexCell(c, box, rx.data(), ry.data(), rz.data(), ids.data(),
                                  (int)order.size());
    if (!c.overflow)
      peclet::voro::clipCellAgainstSdf(c, &pos[3 * i], sdf);
    if (c.overflow) {
      ++out.overflow;
      continue;
    }
    if (c.empty())
      continue;
    out.volume[i] = c.volumePerVertex();
    for (int k = 0; k < c.np; ++k)
      if (c.pnbr[k] == peclet::voro::kBoundaryFacet)
        out.wall[i] = 1;
  }
  return out;
}

template <int MAXP, int MAXT>
Cells deviceCells(const DeviceView& pos, int n) {
  const Real box[3] = {kL, kL, kL};
  const auto sdf = makeSpheres<MemSpace>();
  const auto r = peclet::voro::buildPoreCells<Real, peclet::voro::SdfSpheres<Real>, MAXP, MAXT>(
      pos, n, box, sdf);
  const auto vol = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.volume);
  const auto wall = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.boundary);
  const auto seed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r.seed);
  Cells out;
  out.volume.assign(n, 0);
  out.wall.assign(n, 0);
  out.overflow = r.numOverflow;
  for (int c = 0; c < (int)seed.extent(0); ++c) {
    out.volume[seed(c)] = vol(c);
    out.wall[seed(c)] = wall(c);
  }
  return out;
}

/// Prints the comparison and returns the number of cells off by more than 1e-9 relative.
int compare(const char* name, const Cells& a, const Cells& ref) {
  int bad = 0, badWall = 0, nWall = 0;
  Real worst = 0;
  for (size_t i = 0; i < ref.volume.size(); ++i) {
    const Real e = std::fabs(a.volume[i] - ref.volume[i]) / std::max(ref.volume[i], Real(1e-12));
    worst = std::max(worst, e);
    nWall += ref.wall[i];
    if (e > 1e-9) {
      ++bad;
      badWall += ref.wall[i];
    }
  }
  std::printf("  %-22s %4d of %zu cells differ (%d of %d wall cells), max rel %.3e, overflow %ld\n",
              name, bad, ref.volume.size(), badWall, nWall, worst, a.overflow);
  return bad + (int)a.overflow;
}

int run() {
  std::mt19937 rng(11);
  std::uniform_real_distribution<Real> uni(0, kL);
  const auto sdfHost = makeSpheres<Kokkos::HostSpace>();
  std::vector<Real> pos;
  for (int i = 0; i < 900; ++i) {
    const Real p[3] = {uni(rng), uni(rng), uni(rng)};
    if (sdfHost.eval(p[0], p[1], p[2]) > 0.03)
      pos.insert(pos.end(), p, p + 3);
  }
  const int n = (int)pos.size() / 3;
  DeviceView posD("pos", pos.size());
  Kokkos::deep_copy(posD, Kokkos::View<const Real*, Kokkos::HostSpace>(pos.data(), pos.size()));

  const Cells host = hostCells(pos);
  int bad = host.overflow != 0;
  const Cells production = deviceCells<kMaxPlanes, kMaxTriangles>(posD, n);
  bad += compare("64/112 vs host", production, host);
  const Cells pore = deviceCells<kPoreMaxPlanes, kPoreMaxTriangles>(posD, n);
  bad += compare("128/256 vs host", pore, host);
  bad += compare("128/256 vs 64/112", pore, production);
  int moved = 0;
  for (int r = 1; r < 10; ++r) {
    const Cells again = deviceCells<kPoreMaxPlanes, kPoreMaxTriangles>(posD, n);
    moved += std::memcmp(again.volume.data(), pore.volume.data(), n * sizeof(Real)) != 0;
  }
  std::printf("  128/256 repeated: %d of 9 runs differ from the first\n", moved);
  return bad + moved;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  std::printf("test_wall_clip_capacity on %s\n", Kokkos::DefaultExecutionSpace::name());
  const int bad = run();
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
