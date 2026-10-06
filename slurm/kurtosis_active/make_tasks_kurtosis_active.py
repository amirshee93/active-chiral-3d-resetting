#!/usr/bin/env python
"""tasks.tsv for the Langevin points of Figs. 4 and 5(b),(c) (excess kurtosis Kst),
run with simulation/partial_reset_kurtosis_sim.py via run_kact.sbatch. Columns:
  idx tag case a r D Dr omega v0 uz0 N groups dt teq tmeas seed
Parameters as Figs. 2-3: r=1, omega=2.5, D=1, v0=10, tmeas=200, dt/teq = code defaults.
Scans (unique points only):
  S1 Fig. 4(a): a=0,   uz0 in {0,.5,1},         Dr in GRID_DR (15)
  S2 Fig. 4(b): a=0,   Dr in {0.01,0.5,2},      uz0 in {0,.1,...,1}
  S3 Fig. 5(b): Dr=0.5, uz0 in {0,.5,1},        a in {0,.1,...,.9,.95}
  S4 Fig. 5(c): uz0=0,  a in {0.3,0.6,0.9},     Dr in GRID_DR
Statistics: N_total = 1e5 trajectories per point (K jackknife error ~0.015 at the K maximum,
from a short test run with 1.6e4 x 100 time units giving 0.057), split into replicas so that each
task is <= ~25 min at 1.5e7 particle-steps/s (measured on VACC for the partial MSD runs).
"""
import math, sys

R, OM, D, V0, TMEAS = 1.0, 2.5, 1.0, 10.0, 200.0
GRID_DR = [0.01, 0.01931, 0.03728, 0.07197, 0.1389, 0.2683, 0.5179, 1.0, 1.931,
           3.728, 7.197, 13.89, 26.83, 51.79, 100.0]
UZ11 = [round(0.1 * k, 1) for k in range(11)]
A11 = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
NTOT, RATE, TMAX = 100000, 1.5e7, 25 * 60

def default_dt(Dr):  # = partial_reset_kurtosis_sim.default_dt
    return min(1e-3, 0.02 / max(Dr, 1e-12), 0.0025 / OM, 0.001 / R)
def default_teq(Dr, a):  # = partial_reset_kurtosis_sim.default_teq
    return max(15.0 / (R * (1 - a)), 12.0 / (R + 2 * Dr), 20.0)

pts = {}
def add(scan, a, Dr, uz):
    key = (round(a, 4), round(Dr, 6), round(uz, 3))
    pts.setdefault(key, scan)
for uz in (0, .5, 1):
    for Dr in GRID_DR: add('S1', 0, Dr, uz)
for Dr in (0.01, 0.5, 2.0):
    for uz in UZ11: add('S2', 0, Dr, uz)
for uz in (0, .5, 1):
    for a in A11: add('S3', a, 0.5, uz)
for a in (0.3, 0.6, 0.9):
    for Dr in GRID_DR: add('S4', a, Dr, 0)

rows, cpu = [], 0.0
for (a, Dr, uz), scan in sorted(pts.items(), key=lambda kv: (kv[1], kv[0])):
    dt, teq = default_dt(Dr), default_teq(Dr, a)
    steps = round((teq + TMEAS) / dt)
    t_all = NTOT * steps / RATE
    nrep = max(2, math.ceil(t_all / TMAX))
    nrep = 2 ** math.ceil(math.log2(nrep))
    N = NTOT // nrep
    for rep in range(nrep):
        rows.append((scan, a, Dr, uz, N, 10, dt, teq, rep))
    cpu += t_all
with open('tasks.tsv', 'w') as f:
    f.write('idx\ttag\tcase\ta\tr\tD\tDr\tomega\tv0\tuz0\tN\tgroups\tdt\tteq\ttmeas\tseed\n')
    for i, (scan, a, Dr, uz, N, G, dt, teq, rep) in enumerate(rows):
        tag = f'K_{scan}_a={a:g}_Dr={Dr:g}_uz0={uz:g}_rep{rep}'
        f.write(f'{i}\t{tag}\t{scan}\t{a:g}\t{R:g}\t{D:g}\t{Dr:g}\t{OM:g}\t{V0:g}\t{uz:g}\t{N}\t{G}\t'
                f'{dt:g}\t{teq:.6g}\t{TMEAS:g}\t{910009 + 7919 * i}\n')
from collections import Counter
print(f'{len(pts)} unique parameter points, {len(rows)} array tasks, '
      f'~{cpu/3600:.0f} CPU-h total, per scan:', dict(Counter(pts.values())))
mx = max(NTOT // 1 * 0 + r[4] * round((r[7] + TMEAS) / r[6]) / RATE for r in rows)
print(f'longest task ~{mx/60:.0f} min (sbatch --time=01:00:00 is safe)')
