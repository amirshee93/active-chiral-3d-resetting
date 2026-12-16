#!/usr/bin/env python
"""Figs. 4 and 5(b),(c) data. Pool replicas <results_dir>/K_<scan>_a=<a>_Dr=<Dr>_uz0=<u>_rep<k>.json
(written by slurm/kurtosis_active) and write the files read by figures/fig4.py and figures/fig5.py
(columns: x Kst Kst_err Kst_hier msd msd_err msd_th r4 r4_err N G):
  S1 -> K_vs_Dr_a=0_uz0=<u>.dat      S2 -> K_vs_uz0_Dr=<Dr>.dat
  S3 -> K_vs_a_Dr=0.5_uz0=<u>.dat    S4 -> K_vs_Dr_a=<a>_uz0=0.dat
Points shared between scans (deduplicated in tasks) are copied into every file that needs them.
Kst_hier is K^st from theory/hierarchy.py.
group_acc must be the 14-column second-moment layout.
Usage (from the repo root):
  python analysis/collect_kurtosis_active.py slurm/kurtosis_active/results <out_dir>
The manuscript tables were pooled from runs that stored only <r^2> and <r^4>; they are in
data/kurtosis/pooled_legacy/ and are converted to K^st by analysis/convert_kurtosis.py."""
import glob, json, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulation'))
from collections import defaultdict
import numpy as np
from partial_reset_kurtosis_sim import kst_of_total, N_ACC, C_XX, C_YY, C_ZZ, C_CNT, C_R4
try:
    from hierarchy import solve
except Exception:
    solve = None
res_dir = sys.argv[1] if len(sys.argv) > 1 else 'results'
out_dir = sys.argv[2] if len(sys.argv) > 2 else 'data_active'
pool = defaultdict(list)
for fn in glob.glob(os.path.join(res_dir, 'K_S*_rep*.json')):
    m = re.match(r'.*K_(S\d)_a=([0-9.e-]+)_Dr=([0-9.e-]+)_uz0=([0-9.e-]+)_rep\d+\.json', fn)
    pool[(float(m[2]), float(m[3]), float(m[4]))].append(json.load(open(fn)))
def stats(ds):
    acc = np.vstack([np.array(d['group_acc']) for d in ds]); G = len(acc)
    if acc.shape[1] != N_ACC:
        raise SystemExit(f'group_acc has {acc.shape[1]} columns, not {N_ACC}. '
                         'Re-run partial_reset_kurtosis_sim.py so each group stores the second-moment tensor.')
    tot = acc.sum(axis=0)
    Kp, _, msd, r4, _ = kst_of_total(tot)
    jk = np.array([kst_of_total(tot - acc[g])[0] for g in range(G)])
    Ke = math.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2))
    cnt = acc[:, C_CNT]
    r2 = acc[:, C_XX] + acc[:, C_YY] + acc[:, C_ZZ]
    se = lambda v: float(np.std(v, ddof=1) / math.sqrt(G))
    return Kp, Ke, msd, se(r2 / cnt), ds[0]['theory']['msd'], r4, se(acc[:, C_R4] / cnt), sum(d['params']['N'] for d in ds), G
def Kh(a, Dr, uz):
    return solve(r=1, D=1, omega=2.5, v0=10, Dr=Dr, uz0=uz, a=a)['Kst'] if solve else float('nan')
files = {}
for u in (0, .5, 1): files[f'K_vs_Dr_a=0_uz0={u:g}.dat'] = lambda a, Dr, uz, u=u: (a == 0 and uz == u, Dr)
for d in (0.01, 0.5, 2): files[f'K_vs_uz0_Dr={d:g}.dat'] = lambda a, Dr, uz, d=d: (a == 0 and Dr == d, uz)
for u in (0, .5, 1): files[f'K_vs_a_Dr=0.5_uz0={u:g}.dat'] = lambda a, Dr, uz, u=u: (Dr == 0.5 and uz == u, a)
for aa in (0.3, 0.6, 0.9): files[f'K_vs_Dr_a={aa:g}_uz0=0.dat'] = lambda a, Dr, uz, aa=aa: (a == aa and uz == 0, Dr)
os.makedirs(out_dir, exist_ok=True)
for name, sel in files.items():
    rows = []
    for (a, Dr, uz), ds in pool.items():
        ok, x = sel(a, Dr, uz)
        if ok:
            s = stats(ds); rows.append((x, s[0], s[1], Kh(a, Dr, uz)) + s[2:])
    if rows:
        rows.sort()
        np.savetxt(os.path.join(out_dir, name), np.array(rows), header='x Kst Kst_err Kst_hier msd msd_err msd_th r4 r4_err N G', fmt='%.8g')
        dev = np.array([(r[1] - r[3]) / r[2] for r in rows])
        print(f'{name}: {len(rows)} pts, max |Kst-Kst_hier|/err = {np.nanmax(abs(dev)):.1f}')
