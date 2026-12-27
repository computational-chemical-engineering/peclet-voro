#!/usr/bin/env python3
"""The energies and forces do not depend on the thread schedule: every output of
`Tessellation.energy_forces` (each term alone and all together; periodic, with a solid, with a solid
and power weights) and of `minimize_interface` is bitwise the same in repeated calls, in a second
process, and on a host backend at 1 and 4 threads.

Run without arguments: launches itself once per thread count and compares the digests. (On a device
backend the thread count is only a second process.)
"""
import hashlib
import os
import subprocess
import sys

import numpy as np

REPEATS = 5
THREADS = (1, 4)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def report(name, run):
    """Print the digest of each output of run() (a dict); False if a repeat gives another."""
    first = {k: digest(v) for k, v in run().items()}
    same = all({k: digest(v) for k, v in run().items()} == first for _ in range(REPEATS - 1))
    for k, d in first.items():
        print(f"HASH {name} {k} {d}")
    if not same:
        print(f"REPEAT {name}: another result within one process")
    return same


def child():
    from peclet import voro
    rng = np.random.default_rng(0)
    N, L = 4000, 1.0
    pos, w = rng.random((N, 3)), rng.random(N)
    types = (np.linalg.norm(pos - 0.5, axis=1) < 0.4).astype(np.int32)
    none, tension = np.zeros((2, 2)), np.array([[0.0, 1.0], [1.0, 0.0]])
    sphere = (np.array([1, -1, -1], dtype=np.int32), np.zeros(16))  # as in python/state_hash.py
    sphere[1][[0, 8, 9, 10, 14, 15]] = (0.25, 0.5, 0.5, 0.5, 1.0, 1.0)
    ok = True
    for scene in ("periodic", "solid", "solid+weights"):
        t = voro.Tessellation()
        t.set_domain(extent=(L, L, L))
        if "solid" in scene:
            t.set_geometry(*sphere, root=0)
        if "weights" in scene:
            t.set_weights(w * (0.05 * L / N ** (1.0 / 3.0)) ** 2)
        t.build(pos)
        V = t.get_volumes()
        dEdV = np.where(V > 0, 2.0 * (V * N - 1.0) * N, 0.0)
        terms = {"interface": (tension, {}), "tension": (none, {"facet_tension": 1.0}),
                 "lloyd": (none, {"lloyd": 1.0}), "volume": (none, {"dEdV": dEdV})}
        if "solid" in scene:
            terms["wall"] = (none, {"sigma_wall": np.array([0.3, 1.0])})
        terms["all"] = (tension, {k: v for _, kw in terms.values() for k, v in kw.items()})
        for name, (ten, kw) in terms.items():
            ok &= report(f"{scene}.{name}", lambda: t.energy_forces(types, ten, **kw))
    p = rng.random((500, 3))
    ty = (np.linalg.norm(p - 0.5, axis=1) < 0.3).astype(np.int32)

    def minimize():
        r = voro.minimize_interface(p, ty, (L, L, L), max_iter=8)
        return {"positions": r.positions, "energy": r.energy}

    ok &= report("minimize_interface", minimize)
    return ok


def main():
    if "--child" in sys.argv:
        sys.exit(0 if child() else 1)
    lines, ok = [], True
    for n in THREADS:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"], text=True,
                           stdout=subprocess.PIPE, env=dict(os.environ, OMP_NUM_THREADS=str(n)))
        out = r.stdout.splitlines()
        lines.append([x for x in out if x.startswith("HASH ")])
        ok &= r.returncode == 0 and len(lines[-1]) > 0
        print("\n".join(f"[threads {n}] {x}" for x in out if not x.startswith("HASH ")))
    differ = [a for a, b in zip(*lines) if a != b]
    ok &= not differ and len(lines[0]) == len(lines[1])
    print(f"ENERGY REPEAT {'PASS' if ok else 'FAIL'}: {len(lines[0])} outputs x {REPEATS} calls at "
          f"threads {THREADS}; {len(differ)} differ between the processes")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
