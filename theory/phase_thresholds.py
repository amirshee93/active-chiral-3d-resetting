"""Thresholds for the (omega/r, u0z) phase diagram, complete resetting, r=1, v0=10.
u0z_star(omega/r): exact, Eq. (ustar).
u0z_K(omega/r; D/v0^2): largest u0z for which K(D_r) (moment hierarchy) has an interior
local maximum on D_r in [1e-7, 1e2]; bisection in u0z (14 steps).  Also the onset
omega_c/r where u0z=0 first acquires a maximum.  Output: data/theory/phase_thresholds.npz
Usage: python theory/phase_thresholds.py [n_processes]   (CPU-heavy: minutes to hours)"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
os.makedirs(OUT, exist_ok=True)
import numpy as np
from multiprocessing import Pool
import hierarchy as H
G = np.logspace(-7, 2, 181)
def Kcurve(u, w, D):
    return np.array([H.solve(r=1.0, D=D, Dr=x, omega=w, v0=10.0, uz0=u)['K'] for x in G])
def has_locmax(u, w, D):
    k = Kcurve(u, w, D)
    for i in range(1, len(G) - 1):
        if k[i] > k[i-1] and k[i] >= k[i+1]:
            prom = k[i] - max(k[:i].min(), k[i+1:].min())
            if prom > 1e-6 * abs(k[i]) + 1e-9:
                return True
    return False
def uK(args):
    w, D = args
    if not has_locmax(0.0, w, D): return (D, w, 0.0)
    if has_locmax(1.0, w, D): return (D, w, 1.0)
    lo, hi = 0.0, 1.0
    for _ in range(14):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if has_locmax(m, w, D) else (lo, m)
    return (D, w, 0.5 * (lo + hi))
def onset(D):
    lo, hi = 0.05, 1.0
    assert has_locmax(0.0, hi, D) and not has_locmax(0.0, lo, D)
    for _ in range(16):
        m = np.sqrt(lo * hi)
        lo, hi = (lo, m) if has_locmax(0.0, m, D) else (m, hi)
    return (D, np.sqrt(lo * hi))
if __name__ == '__main__':
    Ds = (0.0, 1.0, 10.0)                         # D/v0^2 = 0, 0.01, 0.1
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as P:
        ons = P.map(onset, Ds); print('onsets', ons, flush=True)
        ws = np.unique(np.r_[np.logspace(-1, 1.7, 28)])
        extra = []
        for D, wc in ons:
            extra += list(wc * np.array([1.0005, 1.002, 1.005, 1.01, 1.02, 1.04, 1.07, 1.1, 1.15, 1.2, 1.3, 1.45, 1.6]))
        ws = np.unique(np.r_[ws, extra])
        res = P.map(uK, [(w, D) for D in Ds for w in ws])
    res = np.array(res)
    y = np.logspace(np.log10(np.sqrt(2) - 1) + 1e-9, 4, 4000)
    f = (y**2 + 2*y - 1) / (4*y**2 + 6*y)
    np.savez(os.path.join(OUT, 'phase_thresholds.npz'), res=res, onsets=np.array(ons), w_star=np.sqrt(y), u_star=np.sqrt(f))
    for row in res: print(*np.round(row, 4))
