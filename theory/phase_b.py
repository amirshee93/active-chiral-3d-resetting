#!/usr/bin/env python
"""Kurtosis boundary a^K(u0z) of Fig. 6(b): partial resetting at omega/r=2.5, r=1, v0=10, D = 1 and 10.
crit(u0z, a, D) is true when K^st(D_r) [theory/hier.py, D_r on 161 log points in 1e-4..1e2] has a local maximum
that exceeds both end values (D_r = 1e-7 and 1e2) and has a drop of at least 1% after it; a^K is the largest a at
which crit holds, found by bisection on [0, 0.7].
Usage (repo root):  python theory/phase_b.py [nproc]   ->  data/theory/phase_b_bis.npz  (key aK: columns D, u0z, a^K)
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
from multiprocessing import Pool
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
import hier
S, _ = hier.numeric_solver(4)
W = 2.5; X = np.logspace(-4, 2, 161); K0X = 1e-7


def crit(u, a, D):
    k = np.array([S(10., D, x, W, 1., a, u)['K'] for x in X]); k0 = S(10., D, K0X, W, 1., a, u)['K']
    return any(k[i] > k[i-1] and k[i] >= k[i+1] and k[i] > max(k0, k[-1]) + 1e-9 and k[i] - k[i+1:].min() > 0.01 * k[i]
               for i in range(1, len(k) - 1))


def f(t):
    D, u = t
    if not crit(u, 0., D): return (D, u, np.nan)
    lo, hi = 0., 0.7
    for _ in range(12):
        m = .5 * (lo + hi); lo, hi = (m, hi) if crit(u, m, D) else (lo, m)
    return (D, u, .5 * (lo + hi))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    U = np.r_[np.linspace(0, 0.8, 33), 0.81, 0.815, 0.8175, 0.8195, 0.79, 0.795, 0.7975]
    with Pool(n) as P:
        R = np.array(P.map(f, [(D, u) for D in (1., 10.) for u in np.unique(U)]))
    out = sys.argv[2] if len(sys.argv) > 2 else REPO / 'data' / 'theory' / 'phase_b_bis.npz'
    np.savez(out, aK=R); print('wrote', out)
