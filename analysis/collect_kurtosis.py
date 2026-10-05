#!/usr/bin/env python
"""Fig. 5(a) data. Pool the replicas of <results_dir>/K_<case>_a=<a>_rep<k>.json (all groups of all
replicas; written by slurm/kurtosis_limits) and write <out_dir>/K_vs_a_<case>.dat with columns
  a  K  K_err  K_th  msd  msd_err  msd_th  r4  r4_err  r4_th  N_particles  n_groups
K = <r^4>/<r^2>^2 - 5/3 (eq. kurtosis); K_err = jackknife over groups;
msd_err, r4_err = standard error over groups.
Usage (from the repo root):
  python analysis/collect_kurtosis.py slurm/kurtosis_limits/results data/kurtosis_limits"""
import glob, json, math, os, re, sys
from collections import defaultdict
import numpy as np

res_dir = sys.argv[1] if len(sys.argv) > 1 else 'results'
out_dir = sys.argv[2] if len(sys.argv) > 2 else 'data'
pool = defaultdict(list)
meta = {}
for fn in sorted(glob.glob(os.path.join(res_dir, 'K_*_rep*.json'))):
    m = re.match(r'K_(\w+?)_a=([0-9.]+)_rep(\d+)\.json', os.path.basename(fn))
    case, a = m.group(1), float(m.group(2))
    d = json.load(open(fn))
    pool[(case, a)].append(d)
os.makedirs(out_dir, exist_ok=True)
for case in sorted({c for c, _ in pool}):
    rows = []
    for a in sorted(a for c, a in pool if c == case):
        ds = pool[(case, a)]
        acc = np.vstack([np.array(d['group_acc']) for d in ds])
        G = acc.shape[0]
        cnt, r2, r4 = acc[:, 7], acc[:, 3], acc[:, 8]
        K = lambda c, x2, x4: (x4 / c) / (x2 / c) ** 2 - 5 / 3
        Kp = K(cnt.sum(), r2.sum(), r4.sum())
        jk = np.array([K(cnt.sum() - cnt[g], r2.sum() - r2[g], r4.sum() - r4[g]) for g in range(G)])
        Kerr = math.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2))
        se = lambda v: float(np.std(v, ddof=1) / math.sqrt(G))
        th = ds[0]['theory']
        Ntot = sum(d['params']['N'] for d in ds)
        rows.append((a, Kp, Kerr, th['K'], r2.sum() / cnt.sum(), se(r2 / cnt), th['msd'],
                     r4.sum() / cnt.sum(), se(r4 / cnt), th['r4'], Ntot, G))
        print(f"{case:9s} a={a:<5g} reps={len(ds)} G={G} N={Ntot}  K={Kp:.4f}+-{Kerr:.4f} th={th['K']:.4f} "
              f"({(Kp-th['K'])/Kerr:+.1f}s)  msd/th={r2.sum()/cnt.sum()/th['msd']:.4f}  r4/th={r4.sum()/cnt.sum()/th['r4']:.4f}")
    p0 = ds[0]['params']
    hdr = (f"# K vs a, {case} limit: r={p0['r']:g} D={p0['D']:g} Dr={p0['Dr']:g} omega={p0['omega']:g} "
           f"v0={p0['v0']:g} uz0={p0['uz0']:g} dt={p0['dt']:g} tmeas={p0['tmeas']:g} teq=max(20,15/(r(1-a)))\n"
           "# a K K_err K_th msd msd_err msd_th r4 r4_err r4_th N_particles n_groups")
    np.savetxt(os.path.join(out_dir, f'K_vs_a_{case}.dat'), np.array(rows), header=hdr, comments='',
               fmt=['%.4g'] + ['%.8g'] * 9 + ['%d', '%d'])
    print('wrote', os.path.join(out_dir, f'K_vs_a_{case}.dat'))
