"""Independent quick Langevin check of the hierarchy K (not production data; parallel Numba).
Usage (from the repo root): python analysis/mc_check_kurtosis.py"""
import numpy as np, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
from numba import njit, prange
from hierarchy import solve

@njit(parallel=True, cache=True)
def run(N, Dr, a, uz0, r, omega, D, v0, dt, neq, nmeas, every, seed):
    out = np.zeros((N, 3))
    u0x = math.sqrt(1 - uz0 * uz0)
    for i in prange(N):
        np.random.seed(seed + i)
        x = y = z = 0.0; ux = u0x; uy = 0.0; uz = uz0
        s2 = 0.0; s4 = 0.0; c = 0.0
        for st in range(neq + nmeas):
            # Euler-Maruyama on Eq. (du) + renormalisation (different scheme from production code)
            ex, ey, ez = np.random.normal(), np.random.normal(), np.random.normal()
            pr = ex * ux + ey * uy + ez * uz
            sq = math.sqrt(2 * Dr * dt)
            nux = ux + (-omega * uy - 2 * Dr * ux) * dt + sq * (ex - pr * ux)
            nuy = uy + (omega * ux - 2 * Dr * uy) * dt + sq * (ey - pr * uy)
            nuz = uz + (-2 * Dr * uz) * dt + sq * (ez - pr * uz)
            nn = math.sqrt(nux * nux + nuy * nuy + nuz * nuz)
            sd = math.sqrt(2 * D * dt)
            x += v0 * ux * dt + sd * np.random.normal()
            y += v0 * uy * dt + sd * np.random.normal()
            z += v0 * uz * dt + sd * np.random.normal()
            ux, uy, uz = nux / nn, nuy / nn, nuz / nn
            if np.random.random() < r * dt:
                x *= a; y *= a; z *= a; ux = u0x; uy = 0.0; uz = uz0
            if st >= neq and (st - neq) % every == 0:
                q = x * x + y * y + z * z
                s2 += q; s4 += q * q; c += 1
        out[i, 0] = s2; out[i, 1] = s4; out[i, 2] = c
    return out

P = dict(r=1.0, D=1.0, omega=2.5, v0=10.0)
pts = [(0.1, 0.0, 0.0), (0.01, 1.0, 0.0), (0.01, 0.0, 0.9), (0.5, 0.5, 0.5)]
for Dr, uz, a in pts:
    dt = 5e-4; teq = max(20, 15 / (1 - a)); tm = 100.0
    N = 16000
    t0 = time.time()
    o = run(N, Dr, a, uz, 1.0, 2.5, 1.0, 10.0, dt, int(teq / dt), int(tm / dt), 100, 1234)
    G = 40; g = o.reshape(G, -1, 3).sum(1)
    K = lambda s: (s[1] / s[2]) / (s[0] / s[2])**2 - 5 / 3
    tot = g.sum(0); jk = np.array([K(tot - g[k]) for k in range(G)])
    err = math.sqrt((G - 1) / G * ((jk - jk.mean())**2).sum())
    th = solve(Dr=Dr, uz0=uz, a=a, **P)
    print(f"Dr={Dr} uz0={uz} a={a}: K_mc={K(tot):.3f}+-{err:.3f}  K_hier={th['K']:.3f}   msd_mc={tot[0]/tot[2]:.2f} msd_th={th['r2']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
