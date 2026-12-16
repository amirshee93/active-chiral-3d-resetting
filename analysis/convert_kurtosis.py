#!/usr/bin/env python
"""Convert the pooled kurtosis tables to the manuscript normalisation
    K^st = <r^4> / mu_4 - 1,   mu_4 = <r^2>^2 + 2 sum_ij <r_i r_j>^2 - 2 |<r>|^4,
so that the passive complete-reset value is 1 (Eqs. of Sec. 4 / Appendix of the manuscript).

The pooled tables (data/kurtosis/pooled_legacy/, written by analysis/collect_kurtosis.py and
analysis/collect_kurtosis_active.py) store the pooled Langevin estimate of <r^4> and its standard
error. Their 'K' column uses an older normalisation and is NOT used anywhere. mu_4 is taken from
theory at each tabulated point:
  * limits (ballistic, passive):  mu_4 = <r^4>_th / (K^st_th + 1) with the closed forms of K^st;
  * active points:                mu_4 from the steady moment hierarchy theory/hier.py (N=4).
Output columns (data/kurtosis/*.dat):
  x  Kst  Kst_err  Kst_th  msd  msd_err  msd_th  r4  r4_err  r4_th  mu4_th  N  groups
Usage (repo root):  python analysis/convert_kurtosis.py
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
from hier import numeric_solver

POOL = REPO / 'data' / 'kurtosis' / 'pooled_legacy'
OUT = REPO / 'data' / 'kurtosis'
R, D, W, V = 1., 1., 2.5, 10.
Kp = lambda a: (1 - a**2) / (1 + a**2)
Kb = lambda a: (1 - a)**2 * (1 + a) * (7 + 4*a + 4*a**2 + a**3) / ((1 + a**2) * (1 + a + a**2) * (5 - 2*a - a**2))
HDR = 'x Kst Kst_err Kst_th msd msd_err msd_th r4 r4_err r4_th mu4_th N groups'


def write(name, rows, note):
    np.savetxt(OUT / name, np.array(rows), fmt='%.17g', header=note + '\n' + HDR)


def limits():
    for fn, Kex, lab in (('K_vs_a_ballistic.dat', Kb, 'ballistic limit (D=0, D_r=0, u0z=0)'),
                         ('K_vs_a_passive.dat', Kp, 'passive limit (v0=0)')):
        d = np.loadtxt(POOL / fn)        # a K_old K_err K_th msd msd_err msd_th r4 r4_err r4_th N n_groups
        rows = []
        for row in d:
            a = row[0]; kth = Kex(a); mu4 = row[9] / (kth + 1)
            rows.append([a, row[7] / mu4 - 1, row[8] / mu4, kth, row[4], row[5], row[6],
                         row[7], row[8], row[9], mu4, row[10], row[11]])
        write(fn, rows, f'K^st vs a, {lab}; x = a')


def active(solve):
    files = sorted(POOL.glob('K_vs_*_uz0=*.dat'))
    for f in files:
        name = f.name
        if name.startswith('K_vs_Dr_a='):        # K_vs_Dr_a=<a>_uz0=<u>.dat
            a = float(name.split('a=')[1].split('_')[0]); u = float(name.split('uz0=')[1][:-4])
            par = lambda x: (x, a, u); xl = 'D_r'; lab = f'a={a:g}, u0z={u:g}'
        elif name.startswith('K_vs_a_Dr='):      # K_vs_a_Dr=<Dr>_uz0=<u>.dat
            dr = float(name.split('Dr=')[1].split('_')[0]); u = float(name.split('uz0=')[1][:-4])
            par = lambda x: (dr, x, u); xl = 'a'; lab = f'D_r={dr:g}, u0z={u:g}'
        else:
            continue
        rows = []
        for row in np.loadtxt(f):                # x K_old K_err K_hier msd msd_err msd_th r4 r4_err N G
            dr, a_, u_ = par(row[0])
            s = solve(V, D, dr, W, R, a_, u_); mu4 = s['r4'] / (s['K'] + 1)
            rows.append([row[0], row[7] / mu4 - 1, row[8] / mu4, s['K'], row[4], row[5], row[6],
                         row[7], row[8], s['r4'], mu4, row[9], row[10]])
        write(name, rows, f'K^st vs {xl}, {lab}; r=1, omega=2.5, D=1, v0=10; x = {xl}')
    for f in sorted(POOL.glob('K_vs_uz0_Dr=*.dat')):  # K_vs_uz0_Dr=<Dr>.dat, a=0
        dr = float(f.name.split('Dr=')[1][:-4]); rows = []
        for row in np.loadtxt(f):
            s = solve(V, D, dr, W, R, 0., row[0]); mu4 = s['r4'] / (s['K'] + 1)
            rows.append([row[0], row[7] / mu4 - 1, row[8] / mu4, s['K'], row[4], row[5], row[6],
                         row[7], row[8], s['r4'], mu4, row[9], row[10]])
        write(f.name, rows, f'K^st vs u0z, D_r={dr:g}, a=0; r=1, omega=2.5, D=1, v0=10; x = u0z')


if __name__ == '__main__':
    limits()
    solve, _ = numeric_solver(4)
    active(solve)
    print('wrote', len(list(OUT.glob('K_vs_*.dat'))), 'tables to', OUT.relative_to(REPO))
