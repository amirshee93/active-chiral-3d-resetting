#!/usr/bin/env python
"""2D histograms of the steady position density for Fig. 2(c)-(e), from the samples of simulation/density_samples.py.
  H2: counts of (x, z) on a 0.5 x 0.5 grid over [-25, 25]^2 (the plotted window)
  Hw: counts on a 0.5 x 0.5 grid over [-60, 60]^2 (used for the 50%/90% highest-density contours)
Usage (repo root):  python analysis/fig2_density_histograms.py [samples_dir]   (default data/samples)
  -> data/fig2/density_Dr=<Dr>.npz
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'data' / 'samples'
WINDOW = 25.0
NB = int(round(2 * WINDOW / 0.5))
edges = np.linspace(-WINDOW, WINDOW, NB + 1)
wide = np.linspace(-60, 60, 241)
for dr in (0.01, 0.33, 10.0):
    Z = np.load(SRC / f'samples_Dr={dr:g}.npz'); S = Z['X']; N = len(S)
    H2, _, _ = np.histogram2d(S[:, 0], S[:, 2], bins=[edges, edges])
    Hw, _, _ = np.histogram2d(S[:, 0], S[:, 2], bins=[wide, wide])
    m2 = (S.astype(float)**2).sum(1)
    np.savez_compressed(REPO / 'data' / 'fig2' / f'density_Dr={dr:g}.npz', H2=H2.astype(np.int32), Hw=Hw.astype(np.int32),
                        edges=edges, wide_edges=wide, N=N, Dr=dr, dt=float(Z['dt']), seed=int(Z['seed']), msd_sample=m2.mean())
    print(f'Dr={dr:g}: N={N}, outside window {np.mean((abs(S[:, 0]) > WINDOW) | (abs(S[:, 2]) > WINDOW)):.2e}, '
          f'outside wide grid {np.mean((abs(S[:, 0]) > 60) | (abs(S[:, 2]) > 60)):.2e}')
