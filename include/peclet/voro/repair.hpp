/**
 * @file device/repair.hpp
 * \brief Part II, Phase 2 — the two-pass gather repair (the moving-point per-step update).
 *
 * `MovingTessellation` keeps the resident topology + geometry of a moving point set and updates it
 * each step WITHOUT a full cold rebuild, falling back to the cold build only when repair cannot
 * close. Per step (`step(pos)`), following dynamic_update_decision_and_plan.md §1/§3:
 *
 *   1. build the per-step grid (buildTessGrid — cheap, memory-bound);
 *   2. re-evaluate every cell on the new positions over its stored topology
 * (ConvexCell::reevalGeometry) and run the convexity/in-sphere certificate, collecting per cell:
 * its own flag (lost-face), the violated-plane partner seeds (the gaining cells of a flip), and the
 * Verlet-skin movers (the insertion trigger the certificate cannot see);
 *   3. **Pass 1** — subset-gather (cold-build kernel over an index list) the set
 *      {flagged ∪ partners ∪ skin-movers}: those cells get exact, freshly-clipped topology +
 * volume;
 *   4. **Pass 2** — subset-gather the NEW face-neighbours of the Pass-1 cells that were not
 * themselves rebuilt (chiefly a far-mover's new neighbours, which never flag — §1c);
 *   5. **verify** — re-run the certificate; if clean, publish; else a bounded number of extra
 *      certificate-driven passes, then fall back to a full cold rebuild (always exact).
 *
 * For separated events this is exact in two passes; the verify + bounded extra passes + rebuild
 * fallback make it exact in general. No adaptive per-backend gate, no single-face repair, no
 * ConnectivityArena, no BVH (those are later phases). One Kokkos path for CUDA/HIP/OpenMP/Serial.
 * Power via the `Weighted` flag.
 *
 * SDF solids (rung A0 of the Voronoi methods plan, `Sdf` template parameter): the cold build and
 * every gather clip against the provider exactly as buildTessellation does, and the wall planes are
 * PERSISTED per cell (WallStore, `wall`) so a re-eval restores them for the seed's displacement.
 * The certify pass adds a BOUNDARY WATCH for what the seed-seed certificate cannot see (a wall has
 * no partner cell): (a) a cell carrying wall planes is flagged for re-gather whenever it moved at
 * all (`wallExact`, default — its tangent planes are anchored to vertices that moved, so only a
 * fresh clip reproduces the cold build) or, in the skin mode (`wallExact=false`), when it moved
 * more than `wallSkin` or a vertex entered the solid; (b) a wall-free cell is flagged when the cold
 * build's clip would commit a plane on it (sdfWouldClip — the exact cold-build decision); (c) an
 * empty cell (seed in the solid) is flagged when its seed re-enters the fluid; (d) a seed that
 * crossed one of its own stored wall planes is flagged. Everything else is unchanged, so the
 * NoSdf instantiation is byte-identical to before.
 *
 * Single-domain: the stored `pnbr` are local indices (== global), stable across steps. The
 * distributed (MPI) driver keeps its store keyed by global id and remaps around this primitive each
 * step.
 */
#ifndef PECLET_VORO_REPAIR_HPP
#define PECLET_VORO_REPAIR_HPP

#include <cmath>
#include <Kokkos_Core.hpp>
#include <string>

#include "peclet/core/common/view.hpp"
#include "peclet/voro/convex_cell.hpp"
#include "peclet/voro/subset_gather.hpp"
#include "peclet/voro/tess_grid.hpp"
#include "peclet/voro/tessellator.hpp"
#include "peclet/voro/topology_store.hpp"

namespace peclet::voro {

/// Per-step repair telemetry.
struct RepairStats {
  /// Which path the Phase-3 adaptive gate took this step.
  enum Route { kTwoPass = 0, kDilated = 1, kRebuildGate = 2 };
  int pass1 = 0;  ///< cells gathered in Pass 1 (flagged ∪ partners ∪ skin-movers, after dilation)
  int pass1Raw = 0;  ///< flagged count BEFORE dilation (the gate signal: pass1Raw/nProc = churn)
  int pass2 = 0;     ///< cells gathered in Pass 2 (new face-neighbours of the movers)
  int extra = 0;     ///< cells gathered across the verify extra-passes
  int surgical = 0;  ///< Pass-1 cells repaired surgically (Phase 4, no grid gather)
  int verifyPasses = 0;  ///< number of verify iterations run
  int wallFlagged = 0;   ///< cells flagged by the SDF boundary watch (0 without an SDF)
  int nearFlagged = 0;   ///< cells flagged by the near-miss (face-gain) check
  Route route = kTwoPass;
  bool fellBack = false;  ///< true if the cold-build fallback was triggered (repair did not close)
};

/// A2a validity diagnostics of a cold (re)build (counts over the maintained cells).
struct BuildReport {
  long buried = 0;         ///< power cells that are empty (exact — see kBuried)
  long reachExceeded = 0;  ///< cells whose search reach passed half the box (min-image invalid)
  long empty = 0;          ///< cells with no volume (in-solid seeds + empty power cells)
  long overflow = 0;       ///< cells that hit a capacity (planes / triangles / facets)
  long incomplete = 0;     ///< cells that reached beyond the seeds examined, before the SDF clip
  long uncovered = 0;      ///< those that still do after it: a neighbour may be missing
  long degenerate = 0;     ///< cells cut through a (near-)cospherical vertex (kDegenerate; valid)
  int overBufferRebuilds = 0;  ///< over-buffer misses of the build (TessellatorResult)
};

/// Resident moving-point tessellation with two-pass gather repair. MAXP/MAXT must match
/// CellBuilder::kMaxP / kMaxT (params.hpp: kMaxPlanes / kMaxTriangles).
template <class Real, int MAXP = kMaxPlanes, int MAXT = kMaxTriangles, bool Weighted = false,
          class Sdf = NoSdf>
struct MovingTessellation {
  using Mem = peclet::core::MemSpace;
  using Exec = peclet::core::ExecSpace;
  using PlanePolicy = std::conditional_t<Weighted, Power, Voronoi>;  // radical vs bisector planes
  static constexpr bool kHasSdf = !std::is_same_v<Sdf, NoSdf>;
  // The certificate/load/re-eval path reads the resident `poke4` plane set by pointer and never
  // touches the edge adjacency, so it uses a LEAN cell with NO `adj` member (TrackAdj=false) —
  // ~MAXT*3*4 bytes smaller per thread, which lifts occupancy on the full-N certify (the GPU
  // repair's hot kernel). Only the cell-BUILDING paths (the gather's CellBuilder, rebuildAdjAll,
  // surgicalRepair) need `adj` to derive poke4, so they use the TrackAdj=true BuildCell.
  using CertCell = ConvexCell<Real, MAXP, MAXT, false>;
  using BuildCell = ConvexCell<Real, MAXP, MAXT, true>;
  using Store = TopologyStore<MAXP, MAXT>;

  int N = 0;  ///< total cells in the resident arrays (single-domain: all; MPI: owned+ghost)
  int nProc =
      0;  ///< cells this instance MAINTAINS (single-domain: N; MPI: owned, [0,nProc)). The grid
          ///< + gather candidates always span all N (ghosts are cut candidates, not maintained).
  int sw = kSearchWindow, densityCount = -1;
  Real L[3] = {1, 1, 1};
  Real tol =
      0;  ///< certificate tolerance (absolute distance); ~1e-4·spacing FP64, ~2e-3·spacing FP32
  Real skin = 0;  ///< Verlet skin width (absolute); a particle moving > skin/2 is a Pass-1 mover
  int verifyCap = 2;  ///< max verify extra-passes before falling back to a full rebuild

  // ---- Phase 3: adaptive three-way gate (decided after the free certificate, before any gather)
  // ----
  bool useGate = true;   ///< high-churn → rebuild routing (the "never slower than rebuild" guard)
  bool profile = false;  ///< the cold build's timing / over-buffer report on stderr
  int lastOverBufferRebuilds = 0;  ///< of the last cold (re)build (BuildReport)
  bool useDilation =
      false;  ///< dense-cluster regional dilation branch. DEFAULT OFF: on Poisson/lattice
              ///< workloads there are no genuine clusters, the verify loop already closes
              ///< the rare cascade, and the per-step count/mark scan is pure overhead. Turn
              ///< on for strongly clustered inputs (the regime it is meant for).
  double churnThresh =
      0.55;  ///< flagged-fraction above which a full rebuild is cheaper than repairing
             ///< (per-backend, set in alloc — GPU rebuild is cheap so it gives up sooner).
  double dilateMaxChurn =
      0.15;  ///< only consider dilation when GLOBAL churn is low (a real local cluster,
             ///< not a uniformly-moderate field where every neighbourhood looks "dense").
  int clusterNbhd = 18;  ///< a cell whose 27-grid-cell neighbourhood has > this many flagged seeds
                         ///< is "dense" (≈ a region far above the field average) and gets dilated.
  // ---- Phase 4: single-face surgical repair (no grid gather; gated, default OFF — see note) ----
  // NEGATIVE RESULT (measured): on this engine surgical re-clip is BOTH slower and not robustly
  // exact, so it stays off. (1) Slower: the cold gather clips closest-first with the
  // security-radius early-out (the cell tightens fast, few live triangles per clip), whereas
  // re-clipping the stored+partner candidates unsorted keeps the cell large and costs more O(#tri)
  // horizon scans — the gather wins. (2) Not exact: a surgically-rebuilt cell that GAINS a
  // neighbour absent from its candidate set stays convex, so the certificate can't see the gain
  // (§1c) and the verify loop can't catch it; the small per-step error then COMPOUNDS in the
  // resident store (maxRelV grew to ~0.5 over a sweep). Making it exact needs the maintained
  // 1-/2-ring candidate set (the ConnectivityArena the plan parks). Kept as the implemented
  // experiment behind this flag; the production path is the Phase-3 gated two-pass gather.
  bool surgical =
      false;  ///< repair flip cells by re-clipping known candidates instead of gathering
  static constexpr int kExtraCap = 8;  ///< per-cell capacity for partner-discovered new neighbours
  // ---- Lawson local convexity certificate (the cheap O(nt) convexity test) ----
  bool localCert =
      true;  ///< use ConvexCell::isLocallyConvexPartners (read each triangle's 4 precomputed
             ///< `poke4` planes — 3 edge-opposite + 4th-face — O(nt)) instead of the brute
             ///< O(nt·np) form. The gather derives poke4 from the clip-maintained edge
             ///< adjacency (computePoke4, no findSharing) into store.poke4, so it is fused
             ///< into the build with no separate maintenance pass, and the cert reads it
             ///< directly each step. With the 4th-face plane the local cert is COMPLETE
             ///< (matches the brute flag set — bench GATE 2), so there is no fallback gate.
  bool adjFresh =
      false;  ///< store.poke4 is valid for the whole current topology. Gathers maintain it
              ///< incrementally (TrackAdj clip + outAdj); a cold buildTessellation does NOT
              ///< emit adj, so it clears this and maybeBuildAdj repopulates lazily (skipped
              ///< on a gate-rebuild so a sustained high-churn regime stays on the brute cert).
  bool useLocalNow = false;  ///< this step's certify uses the local cert (= localCert && adjFresh)

  /// Per-cell StatusBit mask of the last cold (re)build, and of its last gather for a cell that a
  /// step gathered since.
  Kokkos::View<int*, Mem> lastStatus;
  /// The maintained cells that are not certified, by `lastStatus`.
  UncertifiedCells uncertified() const {
    return lastStatus.extent(0) == 0 ? UncertifiedCells{} : countUncertified(lastStatus, nProc);
  }
  /// A2a validity diagnostics, the counts of `lastStatus` over the maintained cells.
  BuildReport report() const {
    BuildReport r;
    if (lastStatus.extent(0) == 0)
      return r;
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, lastStatus);
    for (int i = 0; i < nProc; ++i) {
      const int s = h(i);
      r.buried += (s & kBuried) ? 1 : 0;
      r.reachExceeded += (s & kReachExceeded) ? 1 : 0;
      r.empty += (s & kEmpty) ? 1 : 0;
      r.overflow += (s & kOverflow) ? 1 : 0;
      r.incomplete += (s & kIncomplete) ? 1 : 0;
      r.uncovered += (s & kUncovered) ? 1 : 0;
      r.degenerate += (s & kDegenerate) ? 1 : 0;
    }
    r.overBufferRebuilds = lastOverBufferRebuilds;
    return r;
  }

  WorklistCache<Real> worklists;  ///< of this box and number of cells

  Store store;
  Kokkos::View<Real*, Mem> vol;     // N : cell volumes (the published geometry scalar)
  Kokkos::View<Real*, Mem> xRef;    // 3N : positions at the last (re)build (Verlet reference)
  Kokkos::View<Real*, Mem> weight;  // N : per-seed power weights (empty for Voronoi); DOFs
                                    // alongside positions. Set via setWeights before rebuild/step.

  /// Set the per-seed power weights (Weighted only). Held by reference; the caller keeps it alive.
  void setWeights(const Kokkos::View<Real*, Mem>& w) { weight = w; }

  // ---- near-miss (face-gain) completeness ----
  // The seed-local certificate cannot see a face GAINED from a seed that is not in the stored
  // topology (its bisector drifts into the cell without either seed moving past the Verlet
  // skin): measured ~0.1 % of neighbour relations missed per step, ~1e-3 volume error over long
  // runs. Every (re)build records the candidates whose plane missed the cell by less than
  // `nearMargin` (a multiple of the skin); the certificate re-tests those planes on the current
  // positions and flags both cells when one now cuts. Set useNearMiss=false for the old (cheaper,
  // incomplete) certificate.
  bool useNearMiss = true;
  int kNearCap = 32;                ///< per-cell list capacity (overflow ⇒ re-gather every step)
  Real nearMarginFrac = Real(0.5);  ///< margin = nearMarginFrac · skin
  bool nearFresh = false;  ///< the lists cover every owned cell (a gate-rebuild skips emitting
                           ///< them — its wider search reach costs a third of a cold build — and
                           ///< the first low-churn step afterwards pays ONE emitting rebuild, the
                           ///< adjacency's lazy pattern)
  Kokkos::View<int*, Mem> near, nearCnt;
  Kokkos::View<int, Mem> nearCounter;

  // ---- SDF solid (rung A0) ----
  Sdf sdf;                ///< the geometry provider (replicated on every rank under MPI)
  WallStore<Real> wall;   ///< persisted wall planes (allocated by alloc() when kHasSdf)
  bool wallExact = true;  ///< re-gather every wall-clipped cell that moved (== cold build)
  Real wallSkin = 0;      ///< skin mode (wallExact=false): re-gather a wall cell only past this
  Kokkos::View<int, Mem> wallCounter;
  // scratch
  Kokkos::View<int*, Mem> mask, mask2, mover, rebuilt, wl1, wl2, wlM;
  Kokkos::View<int*, Mem> cellFlag;            // per linear grid-cell flagged-seed count (dilation)
  Kokkos::View<int*, Mem> extraNbr, extraCnt;  // Phase-4 partner-discovered candidate neighbours
  Kokkos::View<int, Mem> counter;
  int gridNcell = 0;

  /// @param nProc_  cells to maintain (default n = single-domain). For the distributed driver pass
  /// the
  ///                owned count: cells [0,nProc) are repaired, [nProc,N) are ghost cut-candidates
  ///                only.
  void alloc(int n, const Real Lbox[3], Real tol_, Real skin_, int sw_ = kSearchWindow,
             int densityCount_ = -1, int nProc_ = -1) {
    N = n;
    nProc = (nProc_ < 0) ? n : nProc_;
    sw = sw_;
    densityCount = densityCount_ < 0 ? n : densityCount_;
    tol = tol_;
    skin = skin_;
    for (int k = 0; k < 3; ++k)
      L[k] = Lbox[k];
    store.alloc(n);
    store.allocPoke4();  // resident local-cert plane set (computed by the gather, read each step by
                         // the cert)
    using Kokkos::view_alloc;
    using Kokkos::WithoutInitializing;
    vol = Kokkos::View<Real*, Mem>("mt.vol", n);
    xRef = Kokkos::View<Real*, Mem>(view_alloc(std::string("mt.xRef"), WithoutInitializing),
                                    (size_t)n * 3);
    mask = Kokkos::View<int*, Mem>("mt.mask", n);
    mask2 = Kokkos::View<int*, Mem>("mt.mask2", n);
    mover = Kokkos::View<int*, Mem>("mt.mover", n);
    rebuilt = Kokkos::View<int*, Mem>("mt.rebuilt", n);
    wl1 = Kokkos::View<int*, Mem>(view_alloc(std::string("mt.wl1"), WithoutInitializing), n);
    wl2 = Kokkos::View<int*, Mem>(view_alloc(std::string("mt.wl2"), WithoutInitializing), n);
    wlM = Kokkos::View<int*, Mem>(view_alloc(std::string("mt.wlM"), WithoutInitializing), n);
    extraNbr = Kokkos::View<int*, Mem>(view_alloc(std::string("mt.extraNbr"), WithoutInitializing),
                                       (size_t)n * kExtraCap);
    extraCnt = Kokkos::View<int*, Mem>("mt.extraCnt", n);
    counter = Kokkos::View<int, Mem>("mt.counter");
    // Per-backend gate threshold: rebuild is cheap + clip-bound on GPU (repair loses past ~50%
    // flagged), expensive on the CPU paths (repair pays out to ~85%). Hand-set from the
    // cross-device sweep; the plan's Phase-3 tuning would fit these from logged (signals vs
    // verify-clean) per backend.
    constexpr bool host = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
    churnThresh = host ? 0.70 : 0.50;
    if (useNearMiss) {
      near = Kokkos::View<int*, Mem>(view_alloc(std::string("mt.near"), WithoutInitializing),
                                     (size_t)n * kNearCap);
      nearCnt = Kokkos::View<int*, Mem>("mt.nearCnt", n);
      nearCounter = Kokkos::View<int, Mem>("mt.nearCounter");
    }
    if constexpr (kHasSdf) {
      wall.alloc(n);
      wallCounter = Kokkos::View<int, Mem>("mt.wallCounter");
      surgical = false;  // the surgical re-clip knows nothing of walls; the gather does
    }
  }

  /// Min-imaged displacement of seed i from its Verlet/wall reference (the position at its last
  /// (re)build). The wall planes are restored relative to this.
  KOKKOS_INLINE_FUNCTION static void dispFromRef(const Kokkos::View<Real*, Mem>& P,
                                                 const Kokkos::View<Real*, Mem>& XR, int i, Real Lx,
                                                 Real Ly, Real Lz, Real& dx, Real& dy, Real& dz) {
    dx = P(3 * i) - XR(3 * i);
    dy = P(3 * i + 1) - XR(3 * i + 1);
    dz = P(3 * i + 2) - XR(3 * i + 2);
    const Real Lxh = Real(0.5) * Lx, Lyh = Real(0.5) * Ly, Lzh = Real(0.5) * Lz;
    dx = dx > Lxh ? dx - Lx : (dx < -Lxh ? dx + Lx : dx);
    dy = dy > Lyh ? dy - Ly : (dy < -Lyh ? dy + Ly : dy);
    dz = dz > Lzh ? dz - Lz : (dz < -Lzh ? dz + Lz : dz);
  }

  /// Full cold (re)build: the production tessellator emitting the resident topology + volume, then
  /// reset the Verlet reference. This is the oracle, the fallback, and the initial build.
  /// @param eagerAdj  populate store.poke4 now (default; the cheap initial/explicit rebuild → next
  /// step is
  ///                  local). A GATE-rebuild passes false: in a high-churn regime we keep
  ///                  rebuilding, so paying rebuildAdjAll every step is wasted — fall back to the
  ///                  brute certificate until churn drops, then maybeBuildAdj rebuilds the
  ///                  adjacency once.
  void rebuild(const Kokkos::View<Real*, Mem>& pos, bool eagerAdj = true) {
    Kokkos::View<long*, Mem> gd;
    const int nBuild =
        (nProc == N) ? -1 : nProc;  // build only the owned cells; ghosts are candidates
    // A gate-rebuild (eagerAdj=false) stays in the high-churn regime and skips the near-miss
    // emission like it skips the adjacency; the lists are rebuilt once churn drops (step()).
    const bool emitNear = useNearMiss && eagerAdj;
    auto res = buildTessellation<Real, Weighted, Sdf>(
        pos, weight, N, L, sw, densityCount, gd, sdf, /*withForceGeom=*/false, nBuild, store.np,
        store.nt, store.pnbr, store.tri, /*outCand=*/{}, /*outCandCnt=*/{}, /*candCap=*/0,
        &worklists, wall, /*withAreaGrad=*/false, emitNear ? near : Kokkos::View<int*, Mem>{},
        emitNear ? nearCnt : Kokkos::View<int*, Mem>{}, emitNear ? kNearCap : 0,
        nearMarginFrac * skin, /*withWallFD=*/false, /*withMoments=*/false, profile);
    nearFresh = emitNear;
    lastStatus = res.status;
    lastOverBufferRebuilds = res.overBufferRebuilds;
    Kokkos::deep_copy(vol, res.view.cellVolume);
    Kokkos::deep_copy(xRef, pos);
    adjFresh = false;  // the cold build does not emit adjacency
    if (eagerAdj)
      maybeBuildAdj(pos);  // the whole topology changed -> repopulate store.poke4 (unless gating)
  }

  /// Compact the nonzero entries of `m[0..nProc)` into `wl`, returning the count.
  int compact(const Kokkos::View<int*, Mem>& m, const Kokkos::View<int*, Mem>& wl) {
    Kokkos::deep_copy(counter, 0);
    auto M = m;
    auto W = wl;
    auto c = counter;
    Kokkos::parallel_for(
        "mt.compact", Kokkos::RangePolicy<Exec>(0, nProc), KOKKOS_LAMBDA(int i) {
          if (M(i))
            W(Kokkos::atomic_fetch_add(&c(), 1)) = i;
        });
    int h = 0;
    Kokkos::deep_copy(h, counter);
    return h;
  }

  /// Re-eval every cell on `pos` over its stored topology, write its volume, and classify it:
  ///   `outMask(i)=1`  if the cell is inconsistent (lost-face) OR is a violated-plane partner of
  ///   some
  ///                   flagging cell (the flip side — fully covered by Pass 1) OR is a skin-mover;
  ///   `outMover(i)=1` if the cell moved > skin/2 since its last (re)build (the INSERTION trigger —
  ///                   only these need their new neighbours expanded in Pass 2, §1c).
  /// `useSkin` gates the mover trigger (off during verify passes — movers are a once-per-step
  /// trigger already folded into Pass 1, and the verify only needs to re-close residual flips).
  /// Power cells, Pass 1 only (outside-seed §10): an empty power cell has nothing to certify and is
  /// re-gathered each step (R-a); a power cell with V ≤ 0 is folded and is rebuilt with its live
  /// neighbours (R-b).
  template <bool Local>
  void certify(const Kokkos::View<Real*, Mem>& pos, const Kokkos::View<int*, Mem>& outMask,
               const Kokkos::View<int*, Mem>& outMover, bool useSkin) {
    Kokkos::deep_copy(outMask, 0);
    if (useSkin)
      Kokkos::deep_copy(outMover, 0);
    // Phase-4: in the Pass-1 certify, also record partner-discovered new neighbours for the
    // surgical path. The gaining cells of a flip are the violated-plane partners; each pair gains
    // the other, so scatter every other partner of a flagging cell onto each partner's
    // extra-candidate list (no dedup — duplicates are harmless no-op clips; overflow past kExtraCap
    // just truncates and the cell falls back to a full gather at verify). Only in Pass 1 (useSkin),
    // and only when surgical is enabled.
    const bool doExtra = surgical && useSkin;
    if (doExtra)
      Kokkos::deep_copy(extraCnt, 0);
    auto EN = extraNbr;
    auto EC = extraCnt;
    constexpr int kCap = kExtraCap;
    auto P = pos;
    auto XR = xRef;
    auto Vv = vol;
    auto M = outMask;
    auto Mv = outMover;
    Store st = store;
    auto Pk4 = store.poke4;
    const Real Lx = L[0], Ly = L[1], Lz = L[2];
    const Real Lxh = Real(0.5) * Lx, Lyh = Real(0.5) * Ly, Lzh = Real(0.5) * Lz;
    const Real tolL = tol, half2 = Real(0.25) * skin * skin;
    const bool skinOn = useSkin;
    const int nP_ = nProc;
    auto Wt =
        weight;  // power weights (empty for Voronoi; captured for reevalGeometry<PlanePolicy>)
    // near-miss (face-gain) check captures
    auto NR = near;
    auto NC = nearCnt;
    auto NCtr = nearCounter;
    const int nearCapL = kNearCap;  // a local: a member read inside the lambda would capture `this`
    const bool nearOn = useNearMiss && useSkin && nearFresh;  // once per step (Pass-1 certify)
    if (nearOn)
      Kokkos::deep_copy(nearCounter, 0);
    // SDF boundary watch captures (force-captured outside the constexpr-if, nvcc rule)
    WallStore<Real> Wl = wall;
    Sdf Sd = sdf;
    auto WC = wallCounter;
    const bool wallExactL = wallExact;
    const Real wallSkin2 = wallSkin * wallSkin;
    if constexpr (kHasSdf)
      Kokkos::deep_copy(wallCounter, 0);
    Kokkos::parallel_for(
        "mt.certify", Kokkos::RangePolicy<Exec>(0, nProc), KOKKOS_LAMBDA(int i) {
          CertCell c;
          st.load(i, c, Lx, Ly, Lz);
          Real dx, dy, dz;
          dispFromRef(P, XR, i, Lx, Ly, Lz, dx, dy, dz);
          const bool wallOk = Wl.load(i, c, dx, dy, dz);  // no-op (true) without a wall store
          // force-capture everything the constexpr boundary watch reads OUTSIDE it (nvcc rule)
          const Sdf SdC = Sd;
          int* wcPtr = WC.data();
          const bool wallExactC = wallExactL;
          const Real wallSkin2C = wallSkin2;
          const Real* wPtr = Wt.data();  // force-capture Wt OUTSIDE the constexpr-if (nvcc rule)
          Real wSelfI = Real(0);
          if constexpr (Weighted)
            wSelfI = Wt(i);
          c.template reevalGeometry<PlanePolicy>(P(3 * i), P(3 * i + 1), P(3 * i + 2), P.data(), Lx,
                                                 Ly, Lz, wSelfI, wPtr);
          Vv(i) = c.volumePerVertex();
          int partners[32];
          int nP = 0;
          bool ok;
          // Force-capture every lambda capture used in the branches OUTSIDE the constexpr-if (nvcc:
          // an extended __host__ __device__ lambda cannot FIRST-capture a variable inside a
          // constexpr-if).
          const unsigned char* pk4 = &Pk4((size_t)i * MAXT * 4);  // poke4 is always allocated
          const Real tl = tolL;
          if constexpr (Local) {
            // Outside-seed cells (a live plane with nn < 0) take the full test (WO-3b). Only a
            // power cell can have one: Voronoi keeps the local test with no scan.
            bool fullTest = false;
            if constexpr (Weighted)
              fullTest = c.anyLiveNegOffset();
            if (fullTest)
              ok = c.isSelfConsistentPartners(tl, partners, 32, nP);
            else
              ok = c.isLocallyConvexPartners(pk4, tl, partners, 32, nP);
          } else {
            (void)pk4;
            ok = c.isSelfConsistentPartners(tl, partners, 32, nP);
          }
          bool mover = false;
          if (skinOn) {
            mover = (dx * dx + dy * dy + dz * dz) > half2;
            if (mover)
              Mv(i) = 1;
          }
          // ---- vanishing power cells (outside-seed §10, R-a/R-b): Pass-1 certify only ----
          // force-capture what the constexpr branch reads OUTSIDE it (nvcc rule)
          int* const mskPtr = M.data();
          const int nOwned = nP_;
          if constexpr (Weighted) {
            if (skinOn) {
              bool vanish = false;
              if (c.nt == 0) {  // R-a: empty power cell (an overflowed cell is stored the same way)
                vanish = true;
                if constexpr (kHasSdf)  // a seed in the solid is empty by the wall, not by power
                  vanish = SdC.eval(P(3 * i), P(3 * i + 1), P(3 * i + 2)) > Real(0);
              } else if (!(Vv(i) > Real(0))) {  // R-b: folded stale topology (NaN included)
                vanish = true;
                for (int t = 0; t < c.nt; ++t) {  // flag every owned live-plane partner
                  if (!c.alive[t])
                    continue;
                  const int ks[3] = {c.t0[t], c.t1[t], c.t2[t]};
                  for (int k : ks) {
                    const int j = c.pnbr[k];
                    if (k >= 6 && j >= 0 && j < nOwned)
                      Kokkos::atomic_exchange(&mskPtr[j], 1);
                  }
                }
              }
              if (vanish) {  // full gather + Pass 2; the flag line below sets M(i)
                mover = true;
                Mv(i) = 1;
              }
            }
          } else {
            (void)mskPtr;
            (void)nOwned;
          }
          // ---- SDF boundary watch (rung A0): what the seed-seed certificate cannot see ----
          bool wflag = false;
          if constexpr (kHasSdf) {
            const Real seed[3] = {P(3 * i), P(3 * i + 1), P(3 * i + 2)};
            if (!wallOk) {
              wflag = true;  // crossed one of its own wall planes
            } else if (Wl.cnt(i) > 0) {
              if (wallExactC || (dx * dx + dy * dy + dz * dz) > wallSkin2C) {
                wflag = true;  // a moved wall cell: only a fresh clip reproduces the cold build
              } else {         // skin mode: keep the planes unless the seed or a vertex entered the
                        // solid (a sagitta-placed plane sits beyond the surface, so the seed can
                        // enter the solid without crossing its own plane)
                if (SdC.eval(seed[0], seed[1], seed[2]) <= Real(0))
                  wflag = true;
                for (int t = 0; t < c.nt && !wflag; ++t)
                  if (c.alive[t] && SdC.eval(seed[0] + c.vx[t], seed[1] + c.vy[t],
                                             seed[2] + c.vz[t]) < Real(-1e-8))
                    wflag = true;
              }
            } else if (c.nt == 0) {
              wflag = SdC.eval(seed[0], seed[1], seed[2]) > Real(0);  // seed back in the fluid
            } else {
              wflag = sdfWouldClip(c, seed, SdC);  // the cold build would cut this cell
            }
            if (wflag)
              Kokkos::atomic_inc(wcPtr);
          }
          // near-miss check: does any recorded non-neighbour plane now cut the cell?
          bool nflag = false;
          if (nearOn) {
            const int nc = NC(i);
            if (nc > nearCapL) {
              nflag = true;  // list overflowed at build: re-gather conservatively
            } else {
              const Real sx = P(3 * i), sy = P(3 * i + 1), sz = P(3 * i + 2);
              for (int q = 0; q < nc; ++q) {
                const int j = NR((size_t)i * nearCapL + q);
                if (j < 0)
                  continue;
                Real rx = P(3 * j) - sx, ry = P(3 * j + 1) - sy, rz = P(3 * j + 2) - sz;
                rx = rx > Lxh ? rx - Lx : (rx < -Lxh ? rx + Lx : rx);
                ry = ry > Lyh ? ry - Ly : (ry < -Lyh ? ry + Ly : ry);
                rz = rz > Lzh ? rz - Lz : (rz < -Lzh ? rz + Lz : rz);
                const Real pv[3] = {rx, ry, rz};
                Real wN = Real(0);
                if constexpr (Weighted)
                  wN = Wt(j);
                const Real off = PlanePolicy::template offsetFromRel<Real>(pv, wSelfI, wN);
                if (c.planeGap(pv, off) > Real(0)) {
                  nflag = true;
                  if (j < nP_)
                    Kokkos::atomic_exchange(&M(j), 1);  // the gain is mutual
                }
              }
            }
            if (nflag)
              Kokkos::atomic_inc(&NCtr());
          }
          if (!ok || mover || wflag || nflag)
            M(i) = 1;
          // only mark partners we MAINTAIN (owned); a ghost partner is the owning rank's
          // responsibility.
          for (int q = 0; q < nP; ++q)
            if (partners[q] < nP_)
              Kokkos::atomic_exchange(&M(partners[q]), 1);
          if (doExtra) {  // each pair of gaining cells gains the other -> seed the surgical
                          // candidate lists
            for (int q = 0; q < nP; ++q) {
              const int cell = partners[q];
              if (cell < 0 || cell >= nP_)
                continue;
              for (int r = 0; r < nP; ++r) {
                if (r == q)
                  continue;
                const int nb = partners[r];
                if (nb < 0)
                  continue;
                const int slot = Kokkos::atomic_fetch_add(&EC(cell), 1);
                if (slot < kCap)
                  EN((size_t)cell * kCap + slot) = nb;
              }
            }
          }
        });
  }

  /// Scoped re-certify: reeval + certificate over ONLY the `n` cells in `list` (refresh their vol),
  /// set outMask(i)=1 for any inconsistent + OR-mark their partners. The verify uses this instead
  /// of a full re-certify: after the gathers, every NON-gathered cell's reeval is bit-identical to
  /// the Pass-1 certify (its store + its neighbours' positions are unchanged), and every gained
  /// edge has BOTH endpoints gathered (a flip's partner endpoints in Pass 1, a mover's new
  /// neighbours in Pass 2), so only the gathered cells can differ — re-checking just them is
  /// provably equivalent to a full re-certify at a fraction of the cost (this is what lets the
  /// small-displacement speedup rise instead of being pinned by a second full-N reeval).
  template <bool Local>
  void certifyList(const Kokkos::View<Real*, Mem>& pos, const Kokkos::View<int*, Mem>& list, int n,
                   const Kokkos::View<int*, Mem>& outMask) {
    Kokkos::deep_copy(outMask, 0);
    if (n <= 0)
      return;
    auto P = pos;
    auto Vv = vol;
    auto M = outMask;
    Store st = store;
    auto Pk4 = store.poke4;
    const Real Lx = L[0], Ly = L[1], Lz = L[2];
    const Real tolL = tol;
    const int nP_ = nProc;
    auto Wt = weight;
    WallStore<Real> Wl = wall;
    auto XR = xRef;
    Kokkos::parallel_for(
        "mt.certifyList", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int s) {
          const int i = list(s);
          CertCell c;
          st.load(i, c, Lx, Ly, Lz);
          {
            Real dx, dy, dz;
            dispFromRef(P, XR, i, Lx, Ly, Lz, dx, dy, dz);
            Wl.load(i, c, dx, dy, dz);  // no-op without a wall store
          }
          const Real* wPtr = Wt.data();  // force-capture Wt OUTSIDE the constexpr-if (nvcc rule)
          Real wSelfI = Real(0);
          if constexpr (Weighted)
            wSelfI = Wt(i);
          c.template reevalGeometry<PlanePolicy>(P(3 * i), P(3 * i + 1), P(3 * i + 2), P.data(), Lx,
                                                 Ly, Lz, wSelfI, wPtr);
          Vv(i) = c.volumePerVertex();
          int partners[32];
          int nP = 0;
          bool ok;
          const unsigned char* pk4 =
              &Pk4((size_t)i * MAXT * 4);  // force-capture poke4 + tol OUTSIDE the
          const Real tl = tolL;            // constexpr-if (nvcc extended-lambda rule)
          if constexpr (Local) {
            // Outside-seed cells (a live plane with nn < 0) take the full test (WO-3b). Only a
            // power cell can have one: Voronoi keeps the local test with no scan.
            bool fullTest = false;
            if constexpr (Weighted)
              fullTest = c.anyLiveNegOffset();
            if (fullTest)
              ok = c.isSelfConsistentPartners(tl, partners, 32, nP);
            else
              ok = c.isLocallyConvexPartners(pk4, tl, partners, 32, nP);
          } else {
            (void)pk4;
            ok = c.isSelfConsistentPartners(tl, partners, 32, nP);
          }
          if (!ok)
            M(i) = 1;
          for (int q = 0; q < nP; ++q)
            if (partners[q] < nP_)
              Kokkos::atomic_exchange(&M(partners[q]), 1);
        });
  }

  /// Repopulate store.poke4 for ALL owned cells from the resident topology — pure topology (brute
  /// findSharing, ConvexCell::rebuildAdjacency), no incremental stitch. Used only after a cold
  /// buildTessellation (which does not emit adjacency); the frequent gathers maintain adj
  /// incrementally. The result is element-for-element identical to the gather's incremental adj
  /// (validated foundation gate), so the two adj sources mix cleanly across the store.
  void rebuildAdjAll(const Kokkos::View<Real*, Mem>& pos) {
    if (!localCert)
      return;
    Store st = store;
    auto P = pos;
    auto Pk4 = store.poke4;
    const Real Lx = L[0], Ly = L[1], Lz = L[2];
    auto Wt = weight;
    WallStore<Real> Wl = wall;
    auto XR = xRef;
    Kokkos::parallel_for(
        "mt.rebuildAdjAll", Kokkos::RangePolicy<Exec>(0, nProc), KOKKOS_LAMBDA(int i) {
          BuildCell c;
          st.load(i, c, Lx, Ly,
                  Lz);  // load brings topology; adj is rebuilt to derive the cert planes
          {
            Real dx, dy, dz;
            dispFromRef(P, XR, i, Lx, Ly, Lz, dx, dy, dz);
            Wl.load(i, c, dx, dy, dz);  // no-op without a wall store
          }
          const Real* wPtr = Wt.data();  // force-capture Wt OUTSIDE the constexpr-if (nvcc rule)
          Real wSelfI = Real(0);
          if constexpr (Weighted)
            wSelfI = Wt(i);
          c.template reevalGeometry<PlanePolicy>(P(3 * i), P(3 * i + 1), P(3 * i + 2), P.data(), Lx,
                                                 Ly, Lz, wSelfI,
                                                 wPtr);  // computePoke4 needs vertices
          c.rebuildAdjacency();
          c.computePoke4(&Pk4((size_t)i * MAXT *
                              4));  // the only thing this pass produces (topology unchanged)
        });
  }
  /// Lazily repopulate store.poke4 on a low-churn step so later steps use the cheap local
  /// certificate. A gate-rebuild clears adjFresh; gating steps return before this runs, so a
  /// sustained high-churn regime keeps falling back to the brute certificate (no adj overhead), and
  /// a low-churn streak pays the full rebuildAdjAll exactly once (then gathers maintain adj
  /// incrementally).
  void maybeBuildAdj(const Kokkos::View<Real*, Mem>& pos) {
    if (localCert && !adjFresh) {
      rebuildAdjAll(pos);
      adjFresh = true;
      useLocalNow = true;
    }
  }

  /// Gather the `n` cells listed in `wl[0..n)` off `grid` (updating store + vol in place), mark
  /// them rebuilt, and RESET their Verlet reference to the current position (their neighbourhood is
  /// now fresh, so the skin/2 mover test for these cells restarts from here — proper per-cell
  /// Verlet). Reuses the per-step grid.
  void gatherSet(const TessGrid<Real>& grid, const Kokkos::View<int*, Mem>& wl, int n,
                 const Kokkos::View<Real*, Mem>& pos) {
    if (n <= 0)
      return;
    // TrackAdj gather: clip stitches the edge adjacency incrementally; the builder derives the cert
    // plane set from it (computePoke4, no findSharing) into store.poke4, so the local cert stays
    // valid for the gathered cells with no separate maintenance pass.
    auto gathered = subsetGather<Real, Weighted, true, Sdf>(
        grid, wl, n, store.np, store.nt, store.pnbr, store.tri, vol, store.poke4, sdf,
        /*withForceGeom=*/false, wall, near, nearCnt, useNearMiss ? kNearCap : 0,
        nearMarginFrac * skin, &worklists);
    auto status = lastStatus;
    auto newStatus = gathered.status;
    auto W = wl;
    auto rb = rebuilt;
    auto P = pos;
    auto XR = xRef;
    Kokkos::parallel_for(
        "mt.markRebuilt", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int s) {
          const int i = W(s);
          rb(i) = 1;
          status(i) = newStatus(i);
          XR(3 * i) = P(3 * i);
          XR(3 * i + 1) = P(3 * i + 1);
          XR(3 * i + 2) = P(3 * i + 2);
        });
  }

  /// Collect into `outMask` the face-neighbours (planes with ≥3 incident live triangles) of the `n`
  /// cells in `wl[0..n)` that have NOT already been rebuilt — the Pass-2 / expansion set.
  void collectNewNbrs(const Kokkos::View<int*, Mem>& wl, int n,
                      const Kokkos::View<int*, Mem>& outMask) {
    Kokkos::deep_copy(outMask, 0);
    if (n <= 0)
      return;
    Store st = store;
    auto rb = rebuilt;
    auto M = outMask;
    const int nP_ = nProc;
    Kokkos::parallel_for(
        "mt.collectNbrs", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int s) {
          const int i = wl(s);
          const int np = st.np(i), nt = st.nt(i);
          for (int k = 6; k < np; ++k) {
            const int j = st.pnbr((size_t)i * MAXP + k);
            if (j < 0 || j >= nP_ || rb(j))
              continue;   // only expand neighbours we MAINTAIN (owned)
            int cnt = 0;  // face = ≥3 incident live triangles
            for (int t = 0; t < nt; ++t) {
              const unsigned w = st.tri((size_t)i * MAXT + t);
              if (!((w >> 24) & 1u))
                continue;
              const int a = (int)(w & 0xffu), b = (int)((w >> 8) & 0xffu),
                        cc = (int)((w >> 16) & 0xffu);
              if (a == k || b == k || cc == k)
                ++cnt;
            }
            if (cnt >= 3)
              Kokkos::atomic_exchange(&M(j), 1);
          }
        });
  }

  /// Phase-4 single-face surgical repair: rebuild each flip cell in wl[0..n) by re-clipping the box
  /// with its KNOWN candidate set — stored neighbours ∪ partner-discovered extras (extraNbr) — at
  /// the current positions, with NO grid gather (the clip is order-independent and only commits
  /// planes that cut, so stale/lost-face neighbours are harmless no-ops). Updates store + vol,
  /// marks rebuilt, resets the Verlet reference. A cell whose candidate set is incomplete comes out
  /// wrong and is caught + re-gathered by the verify loop (the exact fallback) — so surgical is
  /// safe by construction. Used only for FLIP cells; far-mover insertions keep the full gather
  /// (their new neighbours aren't in any candidate list).
  void surgicalRepair(const Kokkos::View<int*, Mem>& wl, int n,
                      const Kokkos::View<Real*, Mem>& pos) {
    if (n <= 0)
      return;
    auto W = wl;
    auto P = pos;
    auto rb = rebuilt;
    auto XR = xRef;
    auto Vv = vol;
    auto EN = extraNbr;
    auto EC = extraCnt;
    constexpr int kCap = kExtraCap;
    Store st = store;
    auto Pk4 = store.poke4;
    const Real Lx = L[0], Ly = L[1], Lz = L[2];
    const Real Lxh = Real(0.5) * Lx, Lyh = Real(0.5) * Ly, Lzh = Real(0.5) * Lz;
    Kokkos::parallel_for(
        "mt.surgical", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(int s) {
          const int i = W(s);
          BuildCell c;
          c.initBox(Lx, Ly, Lz);
          const Real sx = P(3 * i), sy = P(3 * i + 1), sz = P(3 * i + 2);
          const int npi = st.np(i);
          for (int k = 6; k < npi && !c.overflow; ++k) {  // stored neighbours, current positions
            const int j = st.pnbr((size_t)i * MAXP + k);
            if (j < 0)
              continue;
            Real rx = P(3 * j) - sx, ry = P(3 * j + 1) - sy, rz = P(3 * j + 2) - sz;
            rx = rx > Lxh ? rx - Lx : (rx < -Lxh ? rx + Lx : rx);
            ry = ry > Lyh ? ry - Ly : (ry < -Lyh ? ry + Ly : ry);
            rz = rz > Lzh ? rz - Lz : (rz < -Lzh ? rz + Lz : rz);
            const Real nrm[3] = {rx, ry, rz};
            c.clip(nrm, Real(0.5) * (rx * rx + ry * ry + rz * rz), j);
          }
          const int ne = EC(i) < kCap ? EC(i) : kCap;
          for (int e = 0; e < ne && !c.overflow; ++e) {  // partner-discovered new neighbours
            const int j = EN((size_t)i * kCap + e);
            if (j < 0 || j == i)
              continue;
            Real rx = P(3 * j) - sx, ry = P(3 * j + 1) - sy, rz = P(3 * j + 2) - sz;
            rx = rx > Lxh ? rx - Lx : (rx < -Lxh ? rx + Lx : rx);
            ry = ry > Lyh ? ry - Ly : (ry < -Lyh ? ry + Ly : ry);
            rz = rz > Lzh ? rz - Lz : (rz < -Lzh ? rz + Lz : rz);
            const Real nrm[3] = {rx, ry, rz};
            c.clip(nrm, Real(0.5) * (rx * rx + ry * ry + rz * rz), j);
          }
          if (!c.overflow) {
            st.save(i, c);
            Vv(i) = c.volumePerVertex();
            c.computePoke4(
                &Pk4((size_t)i * MAXT * 4));  // refresh the cert plane set for this re-clipped cell
          }
          rb(i) = 1;
          XR(3 * i) = sx;
          XR(3 * i + 1) = sy;
          XR(3 * i + 2) = sz;
        });
  }

  /// Dense-cluster dilation (Phase 3): bin the flagged cells into the linear grid, then add every
  /// owned cell whose 27-grid-cell neighbourhood holds > clusterNbhd flagged seeds to the Pass-1
  /// mask. This over-covers a local cascade in ONE regional gather instead of paying a
  /// kernel-launch per verify iteration. Over-coverage is always safe (a gathered cell is just
  /// re-clipped correctly). Returns true if it added any cell. Uses the linear grid index
  /// (independent of the grid's Morton ordering).
  bool dilate(const TessGrid<Real>& grid, const Kokkos::View<Real*, Mem>& pos) {
    const int dimx = grid.dimx, dimy = grid.dimy, dimz = grid.dimz;
    const int ncell = dimx * dimy * dimz;
    if ((int)cellFlag.extent(0) < ncell)
      cellFlag = Kokkos::View<int*, Mem>(
          Kokkos::view_alloc(std::string("mt.cellFlag"), Kokkos::WithoutInitializing), ncell);
    Kokkos::deep_copy(cellFlag, 0);
    const Real icx = grid.icx, icy = grid.icy, icz = grid.icz;
    auto P = pos;
    auto M = mask;
    auto CF = cellFlag;
    Kokkos::parallel_for(
        "mt.dilate.count", Kokkos::RangePolicy<Exec>(0, nProc), KOKKOS_LAMBDA(int i) {
          if (!M(i))
            return;
          const int gx = ((int)Kokkos::floor(P(3 * i) * icx) % dimx + dimx) % dimx;
          const int gy = ((int)Kokkos::floor(P(3 * i + 1) * icy) % dimy + dimy) % dimy;
          const int gz = ((int)Kokkos::floor(P(3 * i + 2) * icz) % dimz + dimz) % dimz;
          Kokkos::atomic_inc(&CF(gx + gy * dimx + gz * dimx * dimy));
        });
    const int thr = clusterNbhd;
    long added = 0;
    Kokkos::parallel_reduce(
        "mt.dilate.mark", Kokkos::RangePolicy<Exec>(0, nProc),
        KOKKOS_LAMBDA(int i, long& a) {
          if (M(i))
            return;
          const int gx = ((int)Kokkos::floor(P(3 * i) * icx) % dimx + dimx) % dimx;
          const int gy = ((int)Kokkos::floor(P(3 * i + 1) * icy) % dimy + dimy) % dimy;
          const int gz = ((int)Kokkos::floor(P(3 * i + 2) * icz) % dimz + dimz) % dimz;
          int sum = 0;
          for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) {
                const int nx = (gx + dx + dimx) % dimx, ny = (gy + dy + dimy) % dimy,
                          nz = (gz + dz + dimz) % dimz;
                sum += CF(nx + ny * dimx + nz * dimx * dimy);
              }
          if (sum > thr) {
            M(i) = 1;
            ++a;
          }
        },
        added);
    return added > 0;
  }

  /// Launch-time dispatch of the certificate kernel (Change 7): the gate decides local vs brute,
  /// then launches the corresponding COMPILE-TIME specialization — there is no runtime cert branch
  /// inside the kernel. `useLocalNow` is the only place this is decided per step.
  void certifyDispatch(const Kokkos::View<Real*, Mem>& pos, const Kokkos::View<int*, Mem>& outMask,
                       const Kokkos::View<int*, Mem>& outMover, bool useSkin) {
    if (useLocalNow)
      certify<true>(pos, outMask, outMover, useSkin);
    else
      certify<false>(pos, outMask, outMover, useSkin);
  }
  void certifyListDispatch(const Kokkos::View<Real*, Mem>& pos, const Kokkos::View<int*, Mem>& list,
                           int n, const Kokkos::View<int*, Mem>& outMask) {
    if (useLocalNow)
      certifyList<true>(pos, list, n, outMask);
    else
      certifyList<false>(pos, list, n, outMask);
  }

  /// One moving-point update step. Updates store + vol in place from `pos`.
  RepairStats step(const Kokkos::View<Real*, Mem>& pos) {
    RepairStats s;
    auto grid = buildTessGrid<Real, Weighted>(pos, weight, N, L, sw, densityCount,
                                              Kokkos::View<long*, Mem>());
    Kokkos::deep_copy(rebuilt, 0);
    // Use the cheap local certificate whenever store.poke4 is valid for the current topology. With
    // the 4th-face plane included the local cert matches the brute flag set (it is complete, not a
    // subset), so no per-step displacement gate or brute fallback is needed — large moves and
    // teleports are handled by the same detect→gather→verify path. (adj/face4 are invalidated only
    // by a cold rebuild.)
    useLocalNow = localCert && adjFresh;

    // Pass 1: detect (flagged ∪ partners ∪ skin-movers). flagged-commons + their violated-plane
    // partners (the gaining cells) fully cover an isolated flip — no Pass 2 for flips.
    certifyDispatch(pos, mask, mover, /*useSkin=*/true);
    int n1 = compact(mask, wl1);
    s.pass1Raw = n1;
    if constexpr (kHasSdf)
      Kokkos::deep_copy(s.wallFlagged, wallCounter);
    if (useNearMiss)
      Kokkos::deep_copy(s.nearFlagged, nearCounter);

    // Small-displacement fast path: the certificate found every cell consistent and no skin-mover
    // (n1 counts flagged ∪ partners ∪ movers). By the §1 completeness argument a stale topology
    // always flags some cell, so n1==0 ⇒ the stored topology is still Voronoi on the new positions
    // — the re-eval already refreshed every volume, so publish with NO gather and NO verify pass.
    // This is the "almost no cells invalidated" regime: the per-step cost collapses to one re-eval
    // + the grid.
    if (n1 == 0) {
      maybeBuildAdj(pos);
      return s;
    }

    // Phase-3 adaptive gate (decided here, after the FREE certificate, before any gather):
    //   high global churn  -> a full rebuild is cheaper than repairing this many cells;
    //   dense local cluster -> dilate the Pass-1 set by a grid-cell buffer (one regional gather);
    //   else (sparse)       -> the two-pass repair below.
    if (useGate && (double)n1 / (nProc > 0 ? nProc : 1) > churnThresh) {
      rebuild(pos,
              /*eagerAdj=*/false);  // high-churn regime: stay on brute, don't pay adj maintenance
      s.route = RepairStats::kRebuildGate;
      return s;
    }
    if (useNearMiss && !nearFresh) {
      // First low-churn step after gate-rebuilds: the certificate above ran WITHOUT the near-miss
      // lists (incomplete for face gains), so do not repair on it — pay one emitting rebuild
      // (exact) and repair from the next step on with fresh lists.
      rebuild(pos, /*eagerAdj=*/true);
      s.route = RepairStats::kRebuildGate;
      return s;
    }
    if (useGate && useDilation && n1 > 0 && (double)n1 / nProc < dilateMaxChurn &&
        dilate(grid, pos)) {
      n1 = compact(mask, wl1);
      s.route = RepairStats::kDilated;
    }
    s.pass1 = n1;
    int nM = compact(mover, wlM);
    // Pass 1 gather. Phase 4: FLIP cells (flagged non-movers) are repaired SURGICALLY (re-clip
    // known candidates, no grid gather); far-mover insertions keep the full gather (their new
    // neighbours are in no candidate list). Default (surgical off): the whole Pass-1 set goes
    // through the full gather.
    if (surgical && !kHasSdf) {
      auto Msk = mask;
      auto Mv = mover;
      auto M2 = mask2;
      Kokkos::parallel_for(
          "mt.surgMask", Kokkos::RangePolicy<Exec>(0, nProc),
          KOKKOS_LAMBDA(int i) { M2(i) = (Msk(i) && !Mv(i)) ? 1 : 0; });
      int nS =
          compact(mask2, wl1);  // wl1's Pass-1 list no longer needed -> reuse for the flip list
      s.surgical = nS;
      surgicalRepair(wl1, nS, pos);   // flips: no gather
      gatherSet(grid, wlM, nM, pos);  // movers: full gather
    } else {
      gatherSet(grid, wl1, n1, pos);
    }

    // Pass 2: ONLY the new face-neighbours of the skin-MOVERS (the insertion side §1c — those
    // neighbours never flag and are never partners). Expanding every Pass-1 cell would re-clip ~all
    // neighbours of every flip cluster for nothing; movers are the only cells whose rebuild reveals
    // an unflagged gainer.
    collectNewNbrs(wlM, nM, mask2);
    int n2 = compact(mask2, wl2);
    s.pass2 = n2;
    gatherSet(grid, wl2, n2, pos);
    maybeBuildAdj(
        pos);  // first low-churn step after a rebuild: populate adj so verify + next steps go local

    // Verify (scoped): re-certify only the GATHERED cells (every non-gathered cell is provably
    // unchanged — see certifyList). Clean ⇒ publish; else gather the still-flagged ∪ partners
    // (residual coupled flips / tol-degenerate cells) and re-verify, bounded.
    for (int vp = 0; vp < verifyCap + 1; ++vp) {
      const int ng = compact(rebuilt, wl1);  // all cells gathered so far this step
      // Verify with the step's certificate: a far/teleport step already forced useLocalNow=false,
      // so its verify is the COMPLETE brute form (catches far-pokes the gather left on a gathered
      // cell). A small- displacement local step uses the cheap local verify over the
      // freshly-gathered (locally convex) set.
      certifyListDispatch(pos, wl1, ng, mask);
      int nv = compact(mask, wl2);
      s.verifyPasses = vp + 1;
      if (nv == 0)
        return s;  // clean — done
      if (vp == verifyCap)
        break;  // out of budget — fall back
      s.extra += nv;
      gatherSet(grid, wl2, nv, pos);
    }

    // Still dirty after the verify budget: cold rebuild (always exact). Rare; the data point that
    // says "for this step, rebuild was cheaper" — the adaptive gate (Phase 3) will pre-empt it up
    // front.
    rebuild(pos);
    s.fellBack = true;
    return s;
  }
};

}  // namespace peclet::voro

#endif  // PECLET_VORO_REPAIR_HPP
