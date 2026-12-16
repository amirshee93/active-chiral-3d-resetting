#!/usr/bin/env python
"""Langevin steady-state positions under complete resetting for Fig. 8.
Renewal construction: the age T since the last reset is Exp(r); the 3D chiral ABP is integrated from (r=0, u=u0) for a
time T with the integrator of simulation/cr_sim.py (exact rotation by omega*dt about z, geodesic tangent noise step,
renormalised orientation); the last step is shortened to land exactly on T. One seed per particle (seed + i).
Partial resetting (column (d) of Fig. 8) is built from these samples in analysis/fig8_histograms.py, using
r_st = sum_k a^k X_k with independent complete-reset samples X_k.
r=1, D=1, v0=10, N=500000 per set, dt=2e-3.
Usage (repo root):  python simulation/renewal_samples.py   ->  data/samples/samples_w<w>_uz<u0z>_Dr<Dr>.npy (float32; not tracked)
"""
import math
from pathlib import Path
import numpy as np
from numba import njit, prange

REPO = Path(__file__).resolve().parents[1]


@njit(parallel=True, cache=True)
def run(N, v0, D, Dr, w, r, u0x, u0z, dt, seed):
    out = np.empty((N, 3))
    for i in prange(N):
        np.random.seed(seed + i)
        T = np.random.exponential(1.0 / r)
        n = int(T / dt); last = T - n * dt
        x = 0.0; y = 0.0; z = 0.0; ux = u0x; uy = 0.0; uz = u0z
        for k in range(n + 1):
            h = dt if k < n else last
            if h <= 0: break
            sq = math.sqrt(2 * D * h)
            x += v0 * ux * h + sq * np.random.standard_normal()
            y += v0 * uy * h + sq * np.random.standard_normal()
            z += v0 * uz * h + sq * np.random.standard_normal()
            c = math.cos(w * h); s = math.sin(w * h)
            tx = c * ux - s * uy; uy = s * ux + c * uy; ux = tx
            if Dr > 0:
                sr = math.sqrt(2 * Dr * h)
                ex = np.random.standard_normal(); ey = np.random.standard_normal(); ez = np.random.standard_normal()
                pr = ex * ux + ey * uy + ez * uz
                ex = sr * (ex - pr * ux); ey = sr * (ey - pr * uy); ez = sr * (ez - pr * uz)
                m = math.sqrt(ex * ex + ey * ey + ez * ez)
                if m > 0:
                    cm = math.cos(m); sm = math.sin(m) / m
                    ux = ux * cm + ex * sm; uy = uy * cm + ey * sm; uz = uz * cm + ez * sm
                    nn = 1 / math.sqrt(ux * ux + uy * uy + uz * uz); ux *= nn; uy *= nn; uz *= nn
        out[i, 0] = x; out[i, 1] = y; out[i, 2] = z
    return out


# (omega/r, u0z, D_r, seed) of the manuscript sample sets
SEED0 = 20261112
JOBS = [(2.5, 0.0, Dr, 1000003 * (k + 1)) for k, Dr in ((0, 1e-3), (1, 0.1), (5, 10.0))]
JOBS += [(2.5, uz, Dr, SEED0 + 100003 * (1 + 3 * i + j)) for i, uz in enumerate((0.6, 1.0)) for j, Dr in enumerate((1e-3, 0.1, 10.0))]
JOBS += [(0.3, 0.0, Dr, SEED0 + 100003 * (10 + j)) for j, Dr in enumerate((1e-3, 0.1, 10.0))]

if __name__ == '__main__':
    out = REPO / 'data' / 'samples'; out.mkdir(parents=True, exist_ok=True)
    for w, uz, Dr, seed in JOBS:
        X = run(500_000, 10.0, 1.0, Dr, w, 1.0, math.sqrt(max(0.0, 1 - uz * uz)), uz, 2e-3, seed)
        f = out / f'samples_w{w:g}_uz{uz:g}_Dr{Dr:g}.npy'
        np.save(f, X.astype(np.float32)); print(f'{f.name}: MSD {np.mean(np.sum(X**2, 1)):.3f}', flush=True)
