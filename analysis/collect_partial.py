#!/usr/bin/env python
"""Gather the per-task JSON files written by simulation/partial_reset_sim.py into .dat tables.
Used for slurm/partial (-> data/fig3/partial, Figs. 2(a), 3(a),(b)) and slurm/astar (-> data/fig3/astar, Fig. 3(d)).
Only the full_* tables are kept in the repository (the 2-column files repeat their first columns).
2-column files (x, value), x and value:
  MSD_vs_a_Dr=0.5_uz0=<u>.dat            a     <r^2>
  var_vs_a_Dr=0.5_uz0=<u>.dat            a     sigma^2 = <r^2> - |<r>|^2
  MSD_vs_Dr_partial_a=<a>_uz0=<u>.dat    D_r   <r^2>
  var_vs_Dr_partial_a=<a>_uz0=<u>.dat    D_r   sigma^2
Full tables (same names with prefix 'full_') have columns:
  x MSD MSD_err var var_err var*(1-a^2) meansq meansq_err MSD_th var_th meansq_th
Usage (from the repo root):
  python analysis/collect_partial.py slurm/partial/results data/fig3/partial
  python analysis/collect_partial.py slurm/astar/results   data/fig3/astar
"""
import glob, json, os, sys
from collections import defaultdict

res_dir = sys.argv[1] if len(sys.argv) > 1 else 'results'
out_dir = sys.argv[2] if len(sys.argv) > 2 else 'data'
os.makedirs(out_dir, exist_ok=True)
groups = defaultdict(list)
for fn in sorted(glob.glob(os.path.join(res_dir, '*.json'))):
    d = json.load(open(fn))
    p = d['params']
    scan = os.path.basename(fn).split('_')[0] + '_' + os.path.basename(fn).split('_')[1]
    if scan == 'vs_a':
        key = f"vs_a_Dr={p['Dr']:g}_uz0={p['uz0']:.1f}"; x = p['a']
    else:
        key = f"vs_Dr_partial_a={p['a']:g}_uz0={p['uz0']:.1f}"; x = p['Dr']
    groups[key].append((x, d))
worst = []
for key, lst in sorted(groups.items()):
    lst.sort(key=lambda t: t[0])
    with open(f"{out_dir}/MSD_{key}.dat", 'w') as f1, open(f"{out_dir}/var_{key}.dat", 'w') as f2, \
         open(f"{out_dir}/full_{key}.dat", 'w') as f3:
        f3.write('# x MSD MSD_err var var_err var*(1-a^2) meansq meansq_err MSD_th var_th meansq_th\n')
        for x, d in lst:
            a = d['params']['a']; th = d['theory']
            f1.write(f"{x:.6g}\t{d['msd']:.6f}\n")
            f2.write(f"{x:.6g}\t{d['var']:.6f}\n")
            f3.write(f"{x:.6g}\t{d['msd']:.6f}\t{d['msd_err']:.4g}\t{d['var']:.6f}\t{d['var_err']:.4g}\t"
                     f"{d['var']*(1-a*a):.6f}\t{d['meansq']:.6f}\t{d['meansq_err']:.4g}\t"
                     f"{th['msd']:.6f}\t{th['var']:.6f}\t{th['meansq']:.6f}\n")
            worst.append((abs(d['msd'] / th['msd'] - 1), key, x))
    print(f"{key:40s} {len(lst):3d} points")
worst.sort(reverse=True)
n = sum(len(v) for v in groups.values())
print(f"{n} results collected into {out_dir}/")
if worst:
    print('largest |MSD_sim/MSD_th - 1|:', ', '.join(f"{w[0]*100:.2f}% ({w[1]}, x={w[2]:g})" for w in worst[:5]))
