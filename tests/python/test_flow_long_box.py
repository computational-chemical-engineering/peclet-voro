"""FlowSolver in periodic boxes that are not cubes: a Taylor-Green flow in (x, y) decays as in the cube.

    PYTHONPATH=<build tree> python tests/python/test_flow_long_box.py      (or pytest)

16 cells per unit length (jittered lattice, 0.15 h), nu = 0.02, 40 steps to t = 0.2, both layouts. The ratio of
E(t)/E(0) to the exact exp(-4 nu k^2 t) must be within 0.02 of that of the cube and the divergence below 1e-9.
With one box length for the nearest images of the published faces the runs in the long boxes gave NaN.
"""
import functools
import sys

import numpy as np

from peclet import voro

NU, K, T, STEPS, N = 0.02, 2 * np.pi, 0.2, 40, 16
LAYOUTS = ('collocated', 'covolume')
BOXES = ((2, 1, 1), (2, 2, 1), (1, 1, 0.5), (1, 2, 1))


@functools.cache
def decay(layout, extent):
    """(E(T)/E(0) over the exact ratio, largest divergence, sum of the volumes over the box - 1)."""
    box = np.array(extent, float)
    h = 1 / N
    cells = (box * N).astype(int)
    grid = np.stack(np.meshgrid(*[(np.arange(m) + 0.5) * h for m in cells], indexing='ij'), -1).reshape(-1, 3)
    x = (grid + 0.15 * h * np.random.default_rng(1).uniform(-1, 1, grid.shape)) % box
    tessellation = voro.Tessellation()
    tessellation.set_domain(extent=tuple(box))
    tessellation.build(x)
    flow = voro.FlowSolver(tessellation, NU, layout=layout)
    s, c = np.sin(K * x), np.cos(K * x)
    flow.set_velocity(np.stack([s[:, 0] * c[:, 1], -c[:, 0] * s[:, 1], 0 * x[:, 0]], 1))
    start = flow.kinetic_energy()
    flow.set_dt(T / STEPS)
    flow.step(STEPS)
    ratio = flow.kinetic_energy() / start / np.exp(-4 * NU * K * K * T)
    return ratio, flow.max_divergence(), flow.get_volumes().sum() / box.prod() - 1


def check(layout, extent):
    cube, _, _ = decay(layout, (1, 1, 1))
    ratio, divergence, volume = decay(layout, extent)
    ok = abs(ratio - cube) < 0.02 and divergence < 1e-9 and abs(volume) < 1e-12
    print(f'{"PASS" if ok else "FAIL"} {layout} {extent}: E/E0 over exact {ratio:.5f} (cube {cube:.5f}), '
          f'divergence {divergence:.1e}, volumes {volume:.1e}', flush=True)
    return ok


def test_decay_as_in_the_cube():
    assert all([check(layout, extent) for layout in LAYOUTS for extent in BOXES])


if __name__ == '__main__':
    if sys.argv[1:] == ['--one']:  # a single run, for a device build
        sys.exit(0 if check('collocated', (2, 1, 1)) else 1)
    test_decay_as_in_the_cube()
