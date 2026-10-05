#!/usr/bin/env python
"""tasks.tsv for the Fig. 3(d) (a* boundary, fig:astar) Langevin scans at D=0.
r=1, omega=2.5, v0=10, D=0.  D_r scans (15 log-spaced points, 0.01..100) at
  u0z=0.3, a=0.5 (below a*=0.746, nonmonotonic)
  u0z=0.3, a=0.9 (above a*, monotonic)
  u0z=0,   a=0.9 (below a*=0.962, shallow maximum)
dt = min(1e-3, DTDR/Dr) to keep the first-order rotational-step bias small.
Columns: idx tag scan Dr a uz0 N dt teq tmeas seed
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'simulation'))
from partial_reset_sim import default_teq

R, OMEGA = 1.0, 2.5
TMEAS = 200.0
DTDR = 0.005
STEP_BUDGET = 5.0e10        # particle-steps per task
NMAX, NMIN = 30000, 4000
DR_GRID = [float(f"{d:.4g}") for d in np.geomspace(0.01, 100.0, 15)]
CASES = [(0.3, 0.5), (0.3, 0.9), (0.0, 0.9)]

rows = [(d, a, uz) for uz, a in CASES for d in DR_GRID]
with open("tasks.tsv", "w") as f:
    f.write("idx\ttag\tscan\tDr\ta\tuz0\tN\tdt\tteq\ttmeas\tseed\n")
    for i, (d, a, uz) in enumerate(rows):
        dt = min(1e-3, DTDR / d)
        teq = default_teq(d, a, R)
        N = int(min(NMAX, max(NMIN, STEP_BUDGET * dt / (teq + TMEAS))))
        N -= N % 20
        tag = f"vs_Dr_Dr={d:g}_a={a:g}_uz0={uz:.1f}"
        f.write(f"{i}\t{tag}\tvs_Dr\t{d:g}\t{a:g}\t{uz:g}\t{N}\t{dt:.6g}\t{teq:.6g}\t{TMEAS:g}\t{200003 + 7919 * i}\n")
print(len(rows), "tasks written to tasks.tsv")
