#!/usr/bin/env python
"""tasks.tsv for the Fig. 5(a) Langevin runs: excess kurtosis Kst = <r^4>/mu4 - 1
(JCP definition) vs the partial-resetting factor a, in the two closed limits
  passive:   v0 = 0, D = 1, r = 1           (D_r = omega = 0; orientation irrelevant)
  ballistic: D = D_r = omega = 0, v0 = 10, r = 1, u0 = (sqrt(3)/2, 0, 1/2) fixed
a in {0, 0.1, ..., 0.9, 0.95}.  Each point is split into NREP independent replicas
(different seeds, `groups` groups each); collect_kurtosis.py pools all groups.
t_eq = max(20, 15/[r(1-a)]): >= 15 relaxation times of the slowest mode (the mean,
rate r(1-a); r^2 and r^4 relax at r(1-a^2), r(1-a^4)).
Columns: idx tag case a r D Dr omega v0 uz0 N groups dt teq tmeas seed
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'simulation'))
from partial_reset_kurtosis_sim import default_teq

R = 1.0
A_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
TMEAS = 200.0
# dt: chosen so the O(r dt) time-discretisation bias of the fourth-moment ratio stays
# below the statistical error (measured on the previous normalization at
# <= 1.7e-3 passive, dt=1e-3, a=0, and <= 1.5e-3 ballistic, dt=5e-4, a=0;
# < 1e-4 at a>=0.5). The same steps are used for Kst.
CASES = {
    #            D    Dr   omega v0    uz0  N/replica groups NREP  dt
    'passive':   (1.0, 0.0, 0.0, 0.0,  0.5, 50000,    10,    8,   1e-3),
    'ballistic': (0.0, 0.0, 0.0, 10.0, 0.5, 50000,    10,    8,   5e-4),
}

rows = []
for case, (D, Dr, om, v0, uz, N, G, NREP, DT) in CASES.items():
    for a in A_GRID:
        for rep in range(NREP):
            rows.append((case, a, D, Dr, om, v0, uz, N, G, rep, DT))
with open('tasks.tsv', 'w') as f:
    f.write('idx\ttag\tcase\ta\tr\tD\tDr\tomega\tv0\tuz0\tN\tgroups\tdt\tteq\ttmeas\tseed\n')
    for i, (case, a, D, Dr, om, v0, uz, N, G, rep, DT) in enumerate(rows):
        teq = default_teq(Dr, a, R)
        tag = f'K_{case}_a={a:g}_rep{rep}'
        f.write(f'{i}\t{tag}\t{case}\t{a:g}\t{R:g}\t{D:g}\t{Dr:g}\t{om:g}\t{v0:g}\t{uz:g}\t{N}\t{G}\t'
                f'{DT:g}\t{teq:.6g}\t{TMEAS:g}\t{410009 + 7919 * i}\n')
print(len(rows), 'tasks written to tasks.tsv')
