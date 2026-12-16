#!/usr/bin/env python
"""Histograms of Fig. 8 from the Langevin samples of simulation/renewal_samples.py.
For each column (regime point) and D_r in (1e-3, 0.1, 10): radial histogram P(|r|) (bin centres <key>_Dr<Dr>_r, density
<key>_Dr<Dr>_p), histogram of s = |r|/<r^2>^{1/2} (_s, _ps), the sample K^st (_K) and MSD (_r2). Bins with fewer than
25 counts are dropped. Column (d) (partial reset, a=0.6) is built as r_st = sum_k a^k X_k from complete-reset samples X_k
drawn with numpy default_rng(7).
Usage (repo root):  python analysis/fig8_histograms.py [samples_dir]   ->  data/fig8/histograms.npz
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'data' / 'samples'
MINC = 25
DRS = [1e-3, 0.1, 10.0]
COLUMNS = [  # key, omega/r, u0z, a, radial bin, s bin
    ('onlyK_weak', 0.3, 0.0, 0.0, 1.0, 0.08),
    ('both',       2.5, 0.0, 0.0, 0.6, 0.08),
    ('onlyK',      2.5, 0.6, 0.0, 0.8, 0.08),
    ('onlyMSD',    2.5, 0.0, 0.6, 0.7, 0.08),
    ('bothmono',   2.5, 1.0, 0.0, 1.0, 0.08),
]
rng = np.random.default_rng(7)


def hist(x, bins):
    c, e = np.histogram(x, bins)
    m = 0.5 * (e[1:] + e[:-1])
    p = c / (len(x) * np.diff(e))
    ok = c >= MINC
    return m[ok], p[ok]


def Ksample(X):
    m = X.mean(0); S = X.T @ X / len(X); r2 = np.trace(S)
    r4 = np.mean(np.sum(X**2, 1)**2)
    return r4 / (r2**2 + 2 * np.sum(S**2) - 2 * np.sum(m**2)**2) - 1, r2


def partial(P, a, M):
    n = int(np.ceil(np.log(1e-7) / np.log(a))) if a > 0 else 1
    Y = np.zeros((M, 3))
    for k in range(n):
        Y += a**k * P[rng.integers(0, len(P), M)]
    return Y


if __name__ == '__main__':
    out = {}
    for key, w, uz, a, rb, sb in COLUMNS:
        for Dr in DRS:
            P = np.load(SRC / f'samples_w{w:g}_uz{uz:g}_Dr{Dr:g}.npy').astype(float)
            X = P if a == 0 else partial(P, a, len(P))
            K, r2 = Ksample(X)
            R = np.linalg.norm(X, axis=1)
            t = f'{key}_Dr{Dr:g}'
            out[t + '_r'], out[t + '_p'] = hist(R, np.arange(0, 90 + rb, rb))
            out[t + '_s'], out[t + '_ps'] = hist(R / np.sqrt(r2), np.arange(0, 7 + sb, sb))
            out[t + '_K'], out[t + '_r2'] = K, r2
            print(f'{t}: N={len(X)} MSD {r2:.3f}  K^st {K:.4f}')
    np.savez_compressed(REPO / 'data' / 'fig8' / 'histograms.npz', **out)
