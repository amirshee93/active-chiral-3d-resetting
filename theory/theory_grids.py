"""Kurtosis curves, map and ridges for Figs. 4 and 5, in the JCP excess kurtosis Kst.
Parameters as Figs. 2-3: r=1, omega=2.5, D=1, v0=10.
Output: data/theory/theory_kurtosis.npz (read by figures/fig4.py and figures/fig5.py).
Partial resetting drives Kst to 0 (a Gaussian) as a -> 1; the curves do not cross zero.
Usage: python theory/theory_grids.py [n_processes]
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize_scalar

def _K(Dr, uz, a=0.0):
    from hierarchy import solve
    return solve(r=1.0, D=1.0, Dr=float(Dr), omega=2.5, v0=10.0, uz0=float(uz), a=float(a))['Kst']

def row_Dr(args):
    u, a, grid = args
    return [_K(d, u, a) for d in grid]

def row_uz(args):
    d, grid = args
    return [_K(d, u) for u in grid]

def row_a(u):
    af = np.linspace(0, 0.995, 200)
    return [_K(0.5, u, a) for a in af]

def ridge_pt(u):
    """Interior maximum of Kst(D_r) above the D_r -> 0 value; NaN if there is none."""
    g = np.logspace(-6, 2, 241)
    k = np.array([_K(d, u) for d in g])
    i = int(k.argmax())
    if i == 0 or i == len(g) - 1 or k[i] <= _K(1e-9, u):
        return (u, np.nan, np.nan)
    m = minimize_scalar(lambda t: -_K(10**t, u),
                        bounds=(np.log10(g[i - 1]), np.log10(g[i + 1])),
                        method='bounded', options={'xatol': 1e-7})
    return (float(u), float(10**m.x), float(-m.fun))

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    Drf = np.logspace(-4, 2, 361)
    uzf = np.linspace(0, 1, 101)
    af = np.linspace(0, 0.995, 200)
    Drm = np.logspace(-4, 2, 193)
    uzm = np.linspace(0, 1, 101)
    with Pool(nproc) as P:
        K_Dr_uz = np.array(P.map(row_Dr, [(u, 0.0, Drf) for u in (0, 0.5, 1)]))
        K_uz_Dr = np.array(P.map(row_uz, [(d, uzf) for d in (0.01, 0.5, 2.0)]))
        map_K = np.array(P.map(row_Dr, [(u, 0.0, Drm) for u in uzm]))
        K_Dr_a = np.array(P.map(row_Dr, [(0.0, a, Drf) for a in (0, 0.3, 0.6, 0.9)]))
        K_a_uz = np.array(P.map(row_a, (0.0, 0.5, 1.0)))
        uzr = np.r_[np.linspace(0, 0.80, 81), np.linspace(0.801, 0.8197, 20)]
        ridge_K = np.array(P.map(ridge_pt, uzr))
    from hierarchy import msd_exact
    from phase2 import bisect_u, glob_interior
    rm = []
    for u in np.r_[np.linspace(0, 0.505, 102), np.linspace(0.506, 0.5108, 10)]:
        m = minimize_scalar(lambda t, u=u: -msd_exact(10**t, 1, 2.5, 1, 10, u),
                            bounds=(-6, 2), method='bounded', options={'xatol': 1e-7})
        if -6 + 1e-3 < m.x < 2 - 1e-3:
            rm.append((u, 10**m.x, -m.fun))
    w, r = 2.5, 1.0
    uzK = bisect_u(glob_interior, (w, 1.0), n=20)
    uzstar = np.sqrt((w**4 + 2 * w**2 * r**2 - r**4) / (4 * w**4 + 6 * w**2 * r**2))
    path = os.path.join(OUT, 'theory_kurtosis.npz')
    np.savez(path, Dr=Drf, uz=uzf, a=af, map_Dr=Drm, map_uz=uzm,
             K_Dr_uz=K_Dr_uz, K_uz_Dr=K_uz_Dr, map_K=map_K, K_Dr_a=K_Dr_a, K_a_uz=K_a_uz,
             ridge_K=ridge_K, ridge_msd=np.array(rm), uzK=uzK, uzstar=uzstar)
    finite = ridge_K[np.isfinite(ridge_K[:, 1])]
    print('uzK =', uzK, ' uzstar =', uzstar)
    print('K ridge end', finite[-1], ' msd ridge end', rm[-1])
    print('map K range', map_K.min(), map_K.max())
    print('wrote', path)
