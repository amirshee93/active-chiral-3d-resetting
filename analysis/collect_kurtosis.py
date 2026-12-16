#!/usr/bin/env python
"""Fig. 5(a) data. Pool the replicas of <results_dir>/K_<case>_a=<a>_rep<k>.json (all groups of all
replicas; written by slurm/kurtosis_limits) and write <out_dir>/K_vs_a_<case>.dat with columns
  a  Kst  Kst_err  Kst_th  msd  msd_err  msd_th  r4  r4_err  r4_th  N_particles  n_groups
Kst = <r^4>/mu4 - 1 with mu4 from the mean and the full second-moment tensor
(JCP definition); Kst_err = jackknife over groups. msd_err, r4_err = standard error over groups.
group_acc must be the 14-column layout from partial_reset_kurtosis_sim.py.
Usage (from the repo root):
  python analysis/collect_kurtosis.py slurm/kurtosis_limits/results <out_dir>
The manuscript tables were pooled from runs that stored only <r^2> and <r^4>; they are in
data/kurtosis/pooled_legacy/ and are converted to K^st by analysis/convert_kurtosis.py."""
import glob, json, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulation'))
from collections import defaultdict
import numpy as np
from partial_reset_kurtosis_sim import kst_of_total, N_ACC, C_XX, C_YY, C_ZZ, C_CNT, C_R4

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
        if acc.shape[1] != N_ACC:
            raise SystemExit(f'{case} a={a:g}: group_acc has {acc.shape[1]} columns, not {N_ACC}. '
                             'Re-run partial_reset_kurtosis_sim.py so each group stores the second-moment tensor.')
        G = acc.shape[0]
        tot = acc.sum(axis=0)
        Kp, _, msd, r4, _ = kst_of_total(tot)
        jk = np.array([kst_of_total(tot - acc[g])[0] for g in range(G)])
        Kerr = math.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2))
        cnt = acc[:, C_CNT]
        r2 = acc[:, C_XX] + acc[:, C_YY] + acc[:, C_ZZ]
        r4g = acc[:, C_R4]
        se = lambda v: float(np.std(v, ddof=1) / math.sqrt(G))
        th = ds[0]['theory']
        Kth = th.get('Kst', th.get('K'))
        Ntot = sum(d['params']['N'] for d in ds)
        rows.append((a, Kp, Kerr, Kth, msd, se(r2 / cnt), th['msd'],
                     r4, se(r4g / cnt), th['r4'], Ntot, G))
        print(f"{case:9s} a={a:<5g} reps={len(ds)} G={G} N={Ntot}  Kst={Kp:.4f}+-{Kerr:.4f} th={Kth:.4f} "
              f"({(Kp-Kth)/Kerr:+.1f}s)  msd/th={msd/th['msd']:.4f}  r4/th={r4/th['r4']:.4f}")
    p0 = ds[0]['params']
    hdr = (f"# K vs a, {case} limit: r={p0['r']:g} D={p0['D']:g} Dr={p0['Dr']:g} omega={p0['omega']:g} "
           f"v0={p0['v0']:g} uz0={p0['uz0']:g} dt={p0['dt']:g} tmeas={p0['tmeas']:g} teq=max(20,15/(r(1-a)))\n"
           "# a Kst Kst_err Kst_th msd msd_err msd_th r4 r4_err r4_th N_particles n_groups")
    np.savetxt(os.path.join(out_dir, f'K_vs_a_{case}.dat'), np.array(rows), header=hdr, comments='',
               fmt=['%.4g'] + ['%.8g'] * 9 + ['%d', '%d'])
    print('wrote', os.path.join(out_dir, f'K_vs_a_{case}.dat'))
