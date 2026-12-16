#!/usr/bin/env python
"""Langevin steady-state positions under complete resetting, for the densities of Fig. 2(c)-(e).
Renewal construction: the age T since the last reset is Exp(r); the 3D chiral ABP is integrated from (r=0, u=u0)
for a time T (last step shortened to land exactly on T), with the integrator of simulation/partial_reset_sim.py
(exact rotation by omega*dt about z, geodesic rotational-noise step, trapezoidal position update).
Parameters: r=1, omega=2.5, D=1, v0=10, u0z=0. Saves float32 positions (x, y, z).
Usage (repo root):  python simulation/density_samples.py <Dr> <N> <seed>
Manuscript: N=2000000 with seeds 12, 11, 13 for D_r = 0.01, 0.33, 10 (see data/README.md)
  -> data/samples/samples_Dr=<Dr>.npz   (not tracked; run analysis/fig2_density_histograms.py afterwards)
"""
import sys, math
from pathlib import Path
import numpy as np
from numba import njit

REPO = Path(__file__).resolve().parents[1]


@njit(cache=True)
def run(N, Dr, u0x, u0z, r, omega, D, v0, dt, seed):
    np.random.seed(seed)
    out = np.empty((N, 3), dtype=np.float32)
    for i in range(N):
        T = -math.log(1.0 - np.random.random()) / r
        x = 0.0; y = 0.0; z = 0.0; ux = u0x; uy = 0.0; uz = u0z
        t = 0.0
        while t < T:
            h = dt if t + dt <= T else T - t
            t += h
            ox = ux; oy = uy; oz = uz
            c = math.cos(omega * h); s = math.sin(omega * h)
            tx = c * ux - s * uy; uy = s * ux + c * uy; ux = tx
            srot = math.sqrt(2.0 * Dr * h)
            ex = np.random.standard_normal(); ey = np.random.standard_normal(); ez = np.random.standard_normal()
            pr = ex * ux + ey * uy + ez * uz
            ex = srot * (ex - pr * ux); ey = srot * (ey - pr * uy); ez = srot * (ez - pr * uz)
            m = math.sqrt(ex * ex + ey * ey + ez * ez)
            if m > 0.0:
                cm = math.cos(m); sm = math.sin(m) / m
                ux = ux * cm + ex * sm; uy = uy * cm + ey * sm; uz = uz * cm + ez * sm
                nn = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz)
                ux *= nn; uy *= nn; uz *= nn
            hv = 0.5 * v0 * h; stra = math.sqrt(2.0 * D * h)
            x += hv * (ox + ux) + stra * np.random.standard_normal()
            y += hv * (oy + uy) + stra * np.random.standard_normal()
            z += hv * (oz + uz) + stra * np.random.standard_normal()
        out[i, 0] = x; out[i, 1] = y; out[i, 2] = z
    return out


if __name__ == '__main__':
    Dr = float(sys.argv[1]); N = int(sys.argv[2]); seed = int(sys.argv[3]); uz0 = 0.0
    dt = min(1e-3, 0.004 / Dr)
    X = run(N, Dr, math.sqrt(1 - uz0**2), uz0, 1.0, 2.5, 1.0, 10.0, dt, seed)
    out = REPO / 'data' / 'samples'; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'samples_Dr={Dr:g}.npz', X=X, Dr=Dr, dt=dt, seed=seed)
    r2 = (X.astype(np.float64)**2).sum(1)
    lam = 1 + 2 * Dr
    th = 6 + 2 * 100 / (6.25 + lam**2) * (lam + 6.25 * (2 * Dr) / (lam * (1 + 6 * Dr)))
    print(f'Dr={Dr:g} N={N} dt={dt:g} MSD sample {r2.mean():.4f} +- {r2.std()/math.sqrt(N):.4f}, theory {th:.4f}')
