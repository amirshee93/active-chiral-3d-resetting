#!/usr/bin/env python
"""Kurtosis threshold u0z^K(omega/r) of Fig. 6(a): complete resetting (a=0), r=1, v0=10, D = 1 and 10 (D/v0^2 = 0.01, 0.1).
u0z^K is the largest u0z at which K^st(D_r) [moment hierarchy theory/hier.py, D_r on 161 log points in 1e-4..1e2]
has a local maximum above its D_r -> 0 value (evaluated at D_r = 1e-7); located by bisection.
Usage (repo root):  python theory/phase2.py [nproc]   ->  data/theory/phase2.npz  (key uK: columns D, omega/r, u0z^K)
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
X = np.logspace(-4, 2, 161); K0X = 1e-7


def Kc(u, w, D):
    return np.array([S(10., D, x, w, 1., 0., u)['K'] for x in X])


def maxima(k):
    out = []
    for i in range(1, len(k) - 1):
        if k[i] > k[i-1] and k[i] >= k[i+1]:
            prom = k[i] - max(k[:i].min(), k[i+1:].min()); out.append((i, k[i], prom))
    return out


def crit(u, w, D):
    k = Kc(u, w, D); k0 = S(10., D, K0X, w, 1., 0., u)['K']
    return any(v > k0 + 1e-9 for _, v, _ in maxima(k))


def bis(f, lo, hi, n=14):  # f(lo)=True, f(hi)=False
    for _ in range(n):
        m = .5 * (lo + hi); lo, hi = (m, hi) if f(m) else (lo, m)
    return .5 * (lo + hi)


def uK(a):
    w, D = a; f = lambda u: crit(u, w, D)
    us = np.linspace(0, 1, 21); v = [f(u) for u in us]
    if not any(v): return (D, w, 0.)
    if v[-1]: return (D, w, 1.)
    j = max(i for i in range(21) if v[i]); return (D, w, bis(f, us[j], us[j+1]))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    Ds = (1., 10.); ws = np.unique(np.r_[np.logspace(-1, np.log10(60), 80), 2.5, np.linspace(0.2, 0.4, 21)])
    with Pool(n) as P:
        r1 = np.array(P.map(uK, [(w, D) for D in Ds for w in ws]))
    out = sys.argv[2] if len(sys.argv) > 2 else REPO / 'data' / 'theory' / 'phase2.npz'
    np.savez(out, uK=r1); print('wrote', out)
