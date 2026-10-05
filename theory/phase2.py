"""Refined thresholds for the phase diagram (r=1, v0=10; D/v0^2 = 0.01, 0.1).
(1) u0z^K(omega/r): small-D_r slope criterion d K/d D_r |_{D_r->0+} > 0 (definition used in
    the paper for u0z^K; equals the existence of the low-D_r maximum, cross-checked against a
    local-maximum scan in phase_thresholds.py).
(2) Secondary maximum of K at strong torque and nearly aligned resets: for each omega, the
    smallest u0z for which K(D_r) has a local minimum followed by a local maximum in
    D_r in [0.02, 5]; bisection on u0z in [0.8, 1].  Output: data/theory/phase2.npz (read by figures/fig6.py)
Usage: python theory/phase2.py [n_processes]   (CPU-heavy)"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
os.makedirs(OUT, exist_ok=True)
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
import hierarchy as H
h = 1e-6
def K(u, w, D, x): return H.solve(r=1.0, D=D, Dr=x, omega=w, v0=10.0, uz0=u)['K']
def slope(u, w, D): return K(u, w, D, 2*h) - K(u, w, D, h)
def uK(args):
    w, D = args
    if slope(0.0, w, D) <= 0: return (D, w, 0.0)
    if slope(1.0, w, D) > 0: return (D, w, 1.0)
    return (D, w, brentq(lambda u: slope(u, w, D), 0.0, 1.0, xtol=1e-6))
G2 = np.logspace(np.log10(0.02), np.log10(5), 121)
def has_second(u, w, D):
    k = np.array([K(u, w, D, x) for x in G2])
    mins = [i for i in range(1, len(G2)-1) if k[i] < k[i-1] and k[i] <= k[i+1]]
    maxs = [i for i in range(1, len(G2)-1) if k[i] > k[i-1] and k[i] >= k[i+1]]
    return any(j > i for i in mins for j in maxs)
def u2(args):
    w, D = args
    if not has_second(1.0, w, D): return (D, w, np.nan)
    lo, hi = 0.8, 1.0
    if has_second(lo, w, D): return (D, w, lo)
    for _ in range(14):
        m = 0.5*(lo+hi)
        lo, hi = (lo, m) if has_second(m, w, D) else (m, hi)
    return (D, w, 0.5*(lo+hi))
if __name__ == '__main__':
    Ds = (1.0, 10.0)
    wc = {1.0: 0.27779, 10.0: 0.29257}
    ws = np.unique(np.r_[np.logspace(-1, np.log10(60), 90),
                         *[wc[D]*np.linspace(0.995, 1.25, 60) for D in Ds]])
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as P:
        r1 = np.array(P.map(uK, [(w, D) for D in Ds for w in ws]))
        w2 = np.logspace(np.log10(3), np.log10(60), 28)
        r2 = np.array(P.map(u2, [(w, D) for D in Ds for w in w2]))
    np.savez(os.path.join(OUT, 'phase2.npz'), uK=r1, u2=r2)
    for D in Ds:
        s = r2[r2[:, 0] == D]; print('second max D=', D, ' '.join(f'{w:.3g}:{u:.3f}' for _, w, u in s))
        s = r1[r1[:, 0] == D]; print('uK D=', D, 'omega_c ~', s[s[:, 2] > 0][0, 1], 'uK(2.5)=', np.interp(2.5, s[:, 1], s[:, 2]), 'uK(60)=', s[-1, 2])
