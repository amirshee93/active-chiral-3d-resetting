"""Cross-check of the Fig. 6 thresholds, complete resetting, r=1, v0=10.

u0z^K(omega/r; D/v0^2): same definition as theory/phase2.py (interior Kst maximum
above the D_r -> 0 value). There is no onset torque at which the maximum appears.
What this script records instead is the largest omega/r at which that maximum still
exists for every alignment (u0z^K = 1): about 0.68 at D/v0^2 = 0.01, 0.49 at 0.1,
and about 0.70 at D = 0.

The local-maximum boundary uses topographic prominence > 1e-3, as in phase2.py.
Output: data/theory/phase_thresholds.npz.
Usage: python theory/phase_thresholds.py [n_processes]
"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
os.makedirs(OUT, exist_ok=True)
import numpy as np
from multiprocessing import Pool
from phase2 import job_uK, job_u2, window_edge

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    Ds = (0.0, 1.0, 10.0)                         # D/v0^2 = 0, 0.01, 0.1
    with Pool(nproc) as P:
        edges = P.map(window_edge, Ds)
    print('full-alignment edges omega/r', list(zip(Ds, edges)), flush=True)
    ws = np.unique(np.r_[np.logspace(-1, np.log10(60), 24),
                         *[e * np.array([0.97, 1.0, 1.03]) for e in edges]])
    w2 = np.unique(np.r_[np.logspace(np.log10(0.5), np.log10(60), 28)])
    with Pool(nproc) as P:
        res = np.array(P.map(job_uK, [(w, D) for D in Ds for w in ws]))
        u2 = np.array(P.map(job_u2, [(w, D) for D in (1.0, 10.0) for w in w2]))
    y = np.logspace(np.log10(np.sqrt(2) - 1) + 1e-9, 4, 4000)
    f = (y**2 + 2 * y - 1) / (4 * y**2 + 6 * y)
    path = os.path.join(OUT, 'phase_thresholds.npz')
    np.savez(path, res=res, edges=np.array(list(zip(Ds, edges))),
             u2=u2, w_star=np.sqrt(y), u_star=np.sqrt(f))
    for D, e in zip(Ds, edges):
        s = res[res[:, 1] == D]
        print(f'D={D:g} edge={e:.4f} uK(2.5)={np.interp(2.5, s[:, 0], s[:, 2]):.4f}')
    print('wrote', path)
