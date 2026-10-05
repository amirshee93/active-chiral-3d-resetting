"""Compute and cache all moment-hierarchy curves/maps for the merged kurtosis figures.
Parameters as Figs. 2-3: r=1, omega=2.5, D=1, v0=10.  Output: data/theory/theory_kurtosis.npz
(read by figures/fig4.py and figures/fig5.py).  Usage: python theory/theory_grids.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'theory')
os.makedirs(OUT, exist_ok=True)
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from hierarchy import solve, msd_exact
P = dict(r=1.0, D=1.0, omega=2.5, v0=10.0)
K = lambda Dr, uz, a=0.0: solve(Dr=Dr, uz0=uz, a=a, **P)['K']
out = {}
Drf = np.logspace(-2, 2, 241)
uzf = np.linspace(0, 1, 101)
af = np.linspace(0, 0.995, 200)
# Fig 4(a): K vs Dr for uz=0,0.5,1 ; Fig 4(b): K vs uz for Dr=0.01,0.5,2
out['Dr'] = Drf; out['uz'] = uzf; out['a'] = af
out['K_Dr_uz'] = np.array([[K(d, u) for d in Drf] for u in (0, 0.5, 1)])
out['K_uz_Dr'] = np.array([[K(d, u) for u in uzf] for d in (0.01, 0.5, 2.0)])
# Fig 4(c): map
Drm = np.logspace(-2, 2, 161); uzm = np.linspace(0, 1, 101)
out['map_Dr'] = Drm; out['map_uz'] = uzm
out['map_K'] = np.array([[K(d, u) for d in Drm] for u in uzm])
# ridges (interior maxima in Dr) of K and of the MSD
def ridge(f, uzs):
    res = []
    for u in uzs:
        g = np.array([f(d, u) for d in Drm]); i = g.argmax()
        if 0 < i < len(Drm) - 1:
            m = minimize_scalar(lambda t: -f(10**t, u), bracket=(np.log10(Drm[i-1]), np.log10(Drm[i]), np.log10(Drm[i+1])))
            res.append((u, 10**m.x, -m.fun))
    return np.array(res)
uzr = np.linspace(0, 0.99, 100)
out['ridge_K'] = ridge(K, uzr)
out['ridge_msd'] = ridge(lambda d, u: msd_exact(d, 1, 2.5, 1, 10, u), uzr)
# thresholds
h = 1e-6
out['uzK'] = brentq(lambda u: K(2*h, u) - K(h, u), 0.5, 0.95)
w, r = 2.5, 1.0
out['uzstar'] = np.sqrt((w**4 + 2*w**2*r**2 - r**4) / (4*w**4 + 6*w**2*r**2))
# Fig 5(b): K vs a at Dr=0.5 for uz=0,0.5,1 ; Fig 5(c): K vs Dr at uz=0 for a=0,0.3,0.6,0.9
out['K_a_uz'] = np.array([[K(0.5, u, a) for a in af] for u in (0, 0.5, 1)])
out['K_Dr_a'] = np.array([[K(d, 0.0, a) for d in Drf] for a in (0, 0.3, 0.6, 0.9)])
# zero crossings in a
out['a0_uz'] = np.array([brentq(lambda a: K(0.5, u, a), 0.5, 0.9) for u in (0, 0.5, 1)])
np.savez(os.path.join(OUT, 'theory_kurtosis.npz'), **out)
print('uzK =', out['uzK'], ' uzstar =', out['uzstar'], ' a0(Dr=0.5,uz=0,.5,1) =', out['a0_uz'])
print('K ridge end', out['ridge_K'][-1], ' msd ridge end', out['ridge_msd'][-1])
print('map K range', out['map_K'].min(), out['map_K'].max())
