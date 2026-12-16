"""Task lists for the complete-resetting campaigns (Figs. 1(e)-(g), 2(a) top-up, 2(b)).
  tasks_cr.tsv : C_r(t), r=1, Dr=0.5, omega in {0.2,2,20}, u0z in {0,0.5,1}, N=1e6 (cr_sim.py)
  tasks_msd.tsv: complete resetting (a=0) MSD, r=1, omega=2.5, D=1, v0=10 (partial_reset_sim.py)
     F2B: Dr in {0.01,0.5,2}, u0z in {0,0.1,...,0.9,0.95,1}, 4 x 2.5e4 trajectories, dt=1e-3
     F2A: top-up of Fig. 2(a) at Dr = 10^(-2+4k/14), k=10..13, u0z in {0,0.5,1},
          5 x 1e4 trajectories, dt = 0.004/Dr (Dr*dt = 0.004; was 0.014-0.02)
  Usage: python make_tasks.py [--test]"""
import sys, numpy as np
test = '--test' in sys.argv
rng = np.random.default_rng(20261004 + (7 if test else 0))
seeds = iter(rng.choice(10**8, size=2000, replace=False) + 1000)
sfx = '_test' if test else ''
with open(f'tasks_cr{sfx}.tsv', 'w') as f:
    f.write('idx\ttag\tomega\tuz0\tN\tgroups\tdt\tT\tsample_dt\tseed\n')
    i = 0
    combos = [(w, u) for w in (0.2, 2.0, 20.0) for u in (0.0, 0.5, 1.0)]
    if test: combos = [(20.0, 1.0)]
    for w, u in combos:
        N = 20000 if test else 1000000
        f.write(f'{i}\tCR_w={w:g}_uz0={u:g}\t{w:g}\t{u:g}\t{N}\t50\t0.0005\t2.0\t0.01\t{next(seeds)}\n'); i += 1
with open(f'tasks_msd{sfx}.tsv', 'w') as f:
    f.write('idx\ttag\tcase\ta\tr\tD\tDr\tomega\tv0\tuz0\tN\tgroups\tdt\tteq\ttmeas\tseed\n')
    i = 0
    rows = []
    uzs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    for Dr in (0.01, 0.5, 2.0):
        for u in uzs:
            for rep in range(4):
                rows.append(('F2B', Dr, u, 25000, 0.001, rep))
    for k in (10, 11, 12, 13):
        Dr = float(f'{10**(-2 + 4*k/14):.6g}')
        for u in (0.0, 0.5, 1.0):
            for rep in range(5):
                rows.append(('F2A', Dr, u, 10000, float(f'{0.004/Dr:.4g}'), rep))
    if test:
        rows = [('F2B', 0.5, 1.0, 2000, 0.001, 0), ('F2A', 51.7947, 0.0, 500, float(f'{0.004/51.7947:.4g}'), 0)]
    for case, Dr, u, N, dt, rep in rows:
        tm = 20 if test else 200
        f.write(f'{i}\t{case}_Dr={Dr:g}_uz0={u:g}_rep{rep}\t{case}\t0\t1\t1\t{Dr:g}\t2.5\t10\t{u:g}\t{N}\t10\t{dt:g}\t20\t{tm}\t{next(seeds)}\n'); i += 1
print('written', sfx or 'full')
