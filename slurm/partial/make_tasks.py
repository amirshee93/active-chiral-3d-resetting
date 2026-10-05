#!/usr/bin/env python
"""Generate tasks.tsv for the partial-resetting Langevin runs (Fig. 3(a),(b); the a=0 rows also feed Fig. 2(a)).
Columns: idx tag scan Dr a uz0 N dt teq tmeas seed
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'simulation'))
from partial_reset_sim import default_dt, default_teq

R, OMEGA = 1.0, 2.5
TMEAS = 200.0
STEP_BUDGET = 3.0e10        # particle-steps per task (~30-40 min at ~65 ns/step)
NMAX, NMIN = 30000, 4000

A_SCAN = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
DR_GRID = [float(f"{d:.4g}") for d in np.geomspace(0.01, 100.0, 15)]

rows = []
# Fig. 3(a): MSD vs a at Dr = 0.5
for uz in (0.0, 0.5, 1.0):
    for a in A_SCAN:
        rows.append(('vs_a', 0.5, a, uz))
# Fig. 3(b) / Fig. 2(a): MSD vs Dr at uz0 = 0 (priority) then uz0 = 0.5, 1
for uz in (0.0, 0.5, 1.0):
    for a in (0.0, 0.3, 0.6, 0.9):
        for d in DR_GRID:
            rows.append(('vs_Dr', d, a, uz))

with open('tasks.tsv', 'w') as f:
    f.write('idx\ttag\tscan\tDr\ta\tuz0\tN\tdt\tteq\ttmeas\tseed\n')
    for i, (scan, d, a, uz) in enumerate(rows):
        dt = default_dt(d, R, OMEGA)
        teq = default_teq(d, a, R)
        N = int(min(NMAX, max(NMIN, STEP_BUDGET * dt / (teq + TMEAS))))
        N -= N % 20
        tag = f"{scan}_Dr={d:g}_a={a:g}_uz0={uz:.1f}"
        f.write(f"{i}\t{tag}\t{scan}\t{d:g}\t{a:g}\t{uz:g}\t{N}\t{dt:.6g}\t{teq:.6g}\t{TMEAS:g}\t{100003 + 7919 * i}\n")
print(len(rows), 'tasks written to tasks.tsv')
