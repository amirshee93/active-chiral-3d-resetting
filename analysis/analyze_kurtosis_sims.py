"""Chi^2 comparison of the Langevin excess kurtosis Kst with the moment hierarchy (Figs. 4, 5).
Fills in the hierarchy Kst for every collected point and reports deviations per scan.
Reads <data_dir>/K_vs_*.dat (collect_kurtosis_active.py; x Kst Kst_err Kst_hier msd msd_err msd_th r4 r4_err N G)
and writes <data_dir>/sim_vs_theory.txt.
Usage (from the repo root): python analysis/analyze_kurtosis_sims.py <dir of K_vs_*.dat tables>"""
import glob, os, re, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
DATA = sys.argv[1] if len(sys.argv) > 1 else 'data_active'
from hierarchy import solve
P = dict(r=1, D=1, omega=2.5, v0=10)
def params(name, x):
    m = re.match(r'K_vs_Dr_a=([0-9.]+)_uz0=([0-9.]+)\.dat', name)
    if m: return dict(a=float(m[1]), uz0=float(m[2]), Dr=x)
    m = re.match(r'K_vs_uz0_Dr=([0-9.]+)\.dat', name)
    if m: return dict(a=0.0, Dr=float(m[1]), uz0=x)
    m = re.match(r'K_vs_a_Dr=([0-9.]+)_uz0=([0-9.]+)\.dat', name)
    return dict(a=x, Dr=float(m[1]), uz0=float(m[2]))
GRID_DR = [0.01, 0.01931, 0.03728, 0.07197, 0.1389, 0.2683, 0.5179, 1.0, 1.931,
           3.728, 7.197, 13.89, 26.83, 51.79, 100.0]
def scan_of_point(a, Dr, uz):   # same de-duplication order as make_tasks_kurtosis_active.py
    if a == 0 and uz in (0, .5, 1) and Dr in GRID_DR: return 'S1'
    if a == 0 and Dr in (0.01, 0.5, 2.0): return 'S2'
    if Dr == 0.5 and uz in (0, .5, 1): return 'S3'
    return 'S4'
L = []; per = {}
for fn in sorted(glob.glob(os.path.join(DATA, 'K_vs_*.dat'))):
    name = os.path.basename(fn); d = np.loadtxt(fn, ndmin=2)
    for i in range(len(d)):
        p = params(name, d[i, 0]); s = solve(**p, **P)
        d[i, 3] = s['Kst']
        per.setdefault(scan_of_point(p['a'], p['Dr'], p['uz0']), {})[(p['a'], p['Dr'], p['uz0'])] = (d[i, 1], d[i, 2], s['Kst'], d[i, 4], d[i, 6])
    np.savetxt(fn, d, header='x Kst Kst_err Kst_hier msd msd_err msd_th r4 r4_err N G', fmt='%.8g')
    z = (d[:, 1] - d[:, 3]) / d[:, 2]
    L.append(f'{name:32s} n={len(d):2d}  max|dKst|={np.max(abs(d[:,1]-d[:,3])):.4f}  max|dKst|/sig={np.max(abs(z)):.2f}  '
             f'chi2/n={np.mean(z**2):.2f}  max Kst_err={d[:,2].max():.4f}  max|msd/th-1|={np.max(abs(d[:,4]/d[:,6]-1)):.2e}')
L.append('--- per scan (unique points of each scan) ---')
allz = []
for sc in sorted(per):
    v = np.array(list(per[sc].values())); dK = v[:, 0] - v[:, 2]; z = dK / v[:, 1]; allz += list(z)
    k = list(per[sc].keys())[int(np.argmax(abs(z)))]
    L.append(f'{sc}: n={len(v)}  max|dKst|={np.max(abs(dK)):.4f}  max|dKst|/sig={np.max(abs(z)):.2f} (a,Dr,u0z)={k}  '
             f'chi2/n={np.mean(z**2):.2f}  mean dKst/sig={np.mean(z):+.2f}  median Kst_err={np.median(v[:,1]):.4f}  '
             f'max|msd/th-1|={np.max(abs(v[:,3]/v[:,4]-1)):.2e}')
allz = np.array(allz); L.append(f'ALL: n={len(allz)} chi2/n={np.mean(allz**2):.2f}  fraction |z|>2: {np.mean(abs(allz)>2):.3f}  |z|>3: {np.sum(abs(allz)>3)}')
open(os.path.join(DATA, 'sim_vs_theory.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
