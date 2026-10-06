"""Independent quick Langevin check of the hierarchy Kst (not production data; parallel Numba).
Records the mean, the second-moment tensor and <r^4>, and compares Kst = <r^4>/mu4 - 1
with theory/hierarchy.py. Usage (from the repo root): python analysis/mc_check_kurtosis.py"""
import numpy as np, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
from numba import njit, prange
from hierarchy import solve

@njit(parallel=True, cache=True)
def run(N, Dr, a, uz0, r, omega, D, v0, dt, neq, nmeas, every, seed):
    # sx, sy, sz, sxx, syy, szz, sxy, sxz, syz, s4, count
    out = np.zeros((N, 11))
    u0x = math.sqrt(1 - uz0 * uz0)
    for i in prange(N):
        np.random.seed(seed + i)
        x = y = z = 0.0; ux = u0x; uy = 0.0; uz = uz0
        sx = sy = sz = 0.0
        sxx = syy = szz = sxy = sxz = syz = 0.0
        s4 = 0.0; c = 0.0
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
                sx += x; sy += y; sz += z
                sxx += x * x; syy += y * y; szz += z * z
                sxy += x * y; sxz += x * z; syz += y * z
                s4 += q * q; c += 1
        out[i, 0] = sx; out[i, 1] = sy; out[i, 2] = sz
        out[i, 3] = sxx; out[i, 4] = syy; out[i, 5] = szz
        out[i, 6] = sxy; out[i, 7] = sxz; out[i, 8] = syz
        out[i, 9] = s4; out[i, 10] = c
    return out

P = dict(r=1.0, D=1.0, omega=2.5, v0=10.0)
pts = [(0.1, 0.0, 0.0), (0.01, 1.0, 0.0), (0.01, 0.0, 0.9), (0.5, 0.5, 0.5)]
for Dr, uz, a in pts:
    dt = 5e-4; teq = max(20, 15 / (1 - a)); tm = 100.0
    N = 16000
    t0 = time.time()
    o = run(N, Dr, a, uz, 1.0, 2.5, 1.0, 10.0, dt, int(teq / dt), int(tm / dt), 100, 1234)
    G = 40; g = o.reshape(G, -1, 11).sum(1)
    def Krow(s):
        c = s[10]
        m = s[0:3] / c
        S = np.array([[s[3], s[6], s[7]], [s[6], s[4], s[8]], [s[7], s[8], s[5]]]) / c
        r2 = float(np.trace(S)); r4 = s[9] / c; mm = float(m @ m)
        mu4 = r2**2 + 2 * float(np.sum(S * S)) - 2 * mm**2
        return r4 / mu4 - 1
    tot = g.sum(0); jk = np.array([Krow(tot - g[k]) for k in range(G)])
    err = math.sqrt((G - 1) / G * ((jk - jk.mean())**2).sum())
    th = solve(Dr=Dr, uz0=uz, a=a, **P)
    c = tot[10]
    print(f"Dr={Dr} uz0={uz} a={a}: Kst_mc={Krow(tot):.3f}+-{err:.3f}  Kst_hier={th['Kst']:.3f}   "
          f"msd_mc={(tot[3]+tot[4]+tot[5])/c:.2f} msd_th={th['r2']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
