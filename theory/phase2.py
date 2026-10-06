"""Thresholds for Fig. 6 in the JCP excess kurtosis Kst (r=1, v0=10).

u0z^K(omega/r): largest reset alignment at which Kst(D_r) has an interior maximum
strictly above Kst(D_r -> 0). There is no onset torque. For D/v0^2 = 0.01 the
maximum exists at every alignment (u0z^K = 1) when omega/r is below about 0.68,
including the torque-free particle; the window then narrows and saturates near 0.82.
The small-D_r slope is stored as a cross-check and is not the paper threshold.

u2(omega/r): lower edge of the additional local maximum (Fig. 6 hatch) at
D/v0^2 = 0.01. A local maximum counts when its topographic prominence
(scipy.signal.peak_prominences) exceeds 1e-3 and it sits below the global maximum.
The same scan at D/v0^2 = 0.1 is stored as u2_D10 (two narrow bands; not hatched).

Output: data/theory/phase2.npz. The file shipped in the repository is the manuscript
scan (same omega grid as the Fig. 6 hatch). Recomputing it is a dense hierarchy solve,
not a Langevin run; submit it on a VACC compute node rather than a laptop.
Usage: python theory/phase2.py [n_processes]
"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
os.makedirs(OUT, exist_ok=True)
import numpy as np
from multiprocessing import Pool
from scipy.signal import find_peaks, peak_prominences

G = np.logspace(-6, 2, 161)
PROM = 1e-3

def K(Dr, u, w, D, a=0.0):
    import hierarchy as H
    return H.solve(r=1.0, D=D, Dr=Dr, omega=w, v0=10.0, uz0=u, a=a)['Kst']

def curve(u, w, D, a=0.0, grid=G):
    return np.array([K(x, u, w, D, a) for x in grid])

def glob_interior(u, w, D, a=0.0):
    k = curve(u, w, D, a)
    return k.max() > K(1e-9, u, w, D, a) + 1e-9

def slope_pos(u, w, D):
    h = 1e-6
    return K(2 * h, u, w, D) > K(h, u, w, D)

def local_below_global(u, w, D, prom=PROM):
    """Additional local maximum of topographic prominence > prom, below the global one."""
    k = curve(u, w, D)
    idx, _ = find_peaks(k)
    if len(idx) == 0:
        return False
    pr = peak_prominences(k, idx)[0]
    k0 = K(1e-9, u, w, D)
    kg = max(float(k.max()), k0)
    return any((p > prom) and (k[i] < kg - 1e-9) for i, p in zip(idx, pr))

def bisect_u(pred, args, below=True, n=14):
    """Largest u with pred true (region u < u_K) if below, else smallest u with pred true."""
    p0, p1 = pred(0.0, *args), pred(1.0, *args)
    if below:
        if not p0:
            return 0.0
        if p1:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(n):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if pred(m, *args) else (lo, m)
    else:
        if not p1:
            return float('nan')
        if p0:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(n):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if pred(m, *args) else (m, hi)
    return 0.5 * (lo + hi)

def job_uK(args):
    w, D = args
    return (w, D, bisect_u(glob_interior, (w, D), n=20),
            bisect_u(slope_pos, (w, D)))

def job_u2(args):
    w, D = args
    return (w, D, bisect_u(local_below_global, (w, D), below=False, n=16))

def window_edge(D):
    """Largest omega/r at which the Kst maximum still exists for every alignment."""
    def covers(w):
        return glob_interior(1.0, w, D)
    if not covers(0.1):
        return 0.0
    if covers(2.0):
        return 2.0
    lo, hi = 0.1, 2.0
    for _ in range(18):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if covers(m) else (lo, m)
    return 0.5 * (lo + hi)

if __name__ == '__main__':
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    Ds = (1.0, 10.0)
    ws = np.unique(np.r_[np.logspace(-1, np.log10(60), 60), np.linspace(0.55, 1.6, 30)])
    w2 = np.unique(np.r_[np.logspace(np.log10(0.6), np.log10(60), 40), np.linspace(0.62, 1.0, 10)])
    with Pool(nproc) as P:
        uK = np.array(P.map(job_uK, [(w, D) for D in Ds for w in ws]))
        u2 = np.array(P.map(job_u2, [(w, D) for D in Ds for w in w2]))
    path = os.path.join(OUT, 'phase2.npz')
    np.savez(path, uK=uK, u2=u2, w2=w2)
    for D in Ds:
        s = uK[uK[:, 1] == D]
        s = s[np.argsort(s[:, 0])]
        below = s[s[:, 2] < 1 - 1e-9]
        print(f'D/v0^2={D/100:g}  uK(2.5)={np.interp(2.5, s[:, 0], s[:, 2]):.4f}  '
              f'uK(60)={s[-1, 2]:.4f}  first uK<1 at omega/r={below[0, 0] if len(below) else np.nan:.4f}')
        t = u2[u2[:, 1] == D]
        t = t[np.isfinite(t[:, 2])]
        if len(t):
            print(f'  local-max u2: omega/r {t[0, 0]:.3g}..{t[-1, 0]:.3g}, '
                  f'u2 {t[:, 2].min():.3f}..{t[:, 2].max():.3f}')
        else:
            print('  local-max u2: none')
    print('wrote', path)
