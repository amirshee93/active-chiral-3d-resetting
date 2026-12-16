"""Fig. 2 data. Pool the replicate runs of slurm/complete_reset/run_msd.sbatch (partial_reset_sim.py at a=0;
VACC job 5581407 for the paper).
F2B: Fig. 2(b), D_r in {0.01,0.5,2} x 12 values of u0z, 4 reps of N=2.5e4 (total 1e5 trajectories).
F2A: Fig. 2(a) top-up, D_r in {7.19686,13.895,26.827,51.7947} x u0z in {0,0.5,1}, 5 reps of N=1e4 with dt=0.004/D_r.
Reps have equal N, so the pooled value is the plain mean and SE = sqrt(sum SE_k^2)/n_rep.
Fig. 2(a) data = the a=0 partial-resetting runs (data/fig3/partial/full_vs_Dr_partial_a=0_*)
with the four dt-biased large-D_r points replaced by the F2A top-up.
Usage (from the repo root; defaults shown):
  python analysis/collect_msd.py --results slurm/complete_reset/results_msd --partial-data data/fig3/partial --out data/fig2/msd_pooled
Writes fig2a_uz0=<u>.dat, fig2b_Dr=<Dr>.dat and the chi^2 summary msd_agreement.txt to --out."""
import argparse, json, glob, numpy as np
from collections import defaultdict
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--results', type=Path, default=REPO/'slurm'/'complete_reset'/'results_msd')
ap.add_argument('--partial-data', type=Path, default=REPO/'data'/'fig3'/'partial')
ap.add_argument('--out', type=Path, default=REPO/'data'/'fig2'/'msd_pooled')
ARGS = ap.parse_args()
def msd_ss(Dr, r=1., omega=2.5, D=1., v0=10., uz=0.):
    lam = r + 2*Dr
    return 6*D/r + 2*v0**2/(r*(omega**2+lam**2))*(lam+omega**2*(2*Dr+r*uz**2)/(lam*(r+6*Dr)))
groups = defaultdict(list)
for f in sorted(glob.glob(str(ARGS.results/'*.json'))):
    J = json.load(open(f)); p = J['params']
    kind = Path(f).name[:3]
    assert p['a'] == 0 and p['r'] == 1 and p['omega'] == 2.5 and p['D'] == 1 and p['v0'] == 10
    groups[(kind, p['Dr'], p['uz0'])].append((J['msd'], J['msd_err'], p['N'], p['dt'], J['theory']['msd']))
rows = {}
for (kind, Dr, uz), L in sorted(groups.items()):
    L = np.array(L); n = len(L)
    assert np.all(L[:, 2] == L[0, 2])
    m = L[:, 0].mean(); e = np.sqrt((L[:, 1]**2).sum())/n; th = msd_ss(Dr, uz=uz)
    assert abs(th/L[0, 4]-1) < 1e-9
    rows[(kind, Dr, uz)] = (m, e, th, n, int(L[:, 2].sum()), L[0, 3])
out = []
for kind in ('F2B', 'F2A'):
    sel = [(k, v) for k, v in rows.items() if k[0] == kind]
    dev = np.array([v[0]/v[2]-1 for k, v in sel]); z = np.array([(v[0]-v[2])/v[1] for k, v in sel])
    rel = np.array([v[1]/v[2] for k, v in sel])
    out.append(f'{kind}: {len(sel)} points, reps {sorted(set(v[3] for k,v in sel))}, N_tot {sorted(set(v[4] for k,v in sel))}; '
               f'max|dev| {np.abs(dev).max():.3%}, mean dev {dev.mean():+.3%}, max rel SE {rel.max():.3%}, chi2/n {np.mean(z**2):.2f}, max|z| {np.abs(z).max():.2f}')
    for k, v in sel: out.append(f'   Dr={k[1]:<8g} uz0={k[2]:<5g} msd={v[0]:.5g} +- {v[1]:.2g}  th={v[2]:.5g}  dev={v[0]/v[2]-1:+.3%}  z={(v[0]-v[2])/v[1]:+.2f}  dt={v[5]:.3g}')
# pooled files
P = ARGS.out; P.mkdir(parents=True, exist_ok=True)
for Dr in (0.01, 0.5, 2.0):
    A = np.array([(k[2], *v[:3]) for k, v in sorted(rows.items()) if k[0] == 'F2B' and k[1] == Dr])
    np.savetxt(P/f'fig2b_Dr={Dr:g}.dat', A, header='u0z MSD MSD_err MSD_theory  (pooled, job 5581407)', fmt='%.8g')
src = ARGS.partial_data
alldev = []; allz = []
for uz in (0.0, 0.5, 1.0):
    old = np.loadtxt(src/f'full_vs_Dr_partial_a=0_uz0={uz:.1f}.dat')
    A = []
    for x, y, e in old[:, :3]:
        hit = [v for k, v in rows.items() if k[0] == 'F2A' and k[2] == uz and abs(k[1]/x-1) < 1e-3]
        if hit: y, e = hit[0][:2]; src_flag = 1
        else: src_flag = 0
        th = msd_ss(x, uz=uz); A.append((x, y, e, th, src_flag)); alldev.append(y/th-1); allz.append((y-th)/e)
    np.savetxt(P/f'fig2a_uz0={uz:g}.dat', np.array(A), header='D_r MSD MSD_err MSD_theory replaced_by_topup(1)', fmt='%.8g')
alldev = np.array(alldev); allz = np.array(allz)
out.append(f'Fig2(a) final (45 points): max|dev| {np.abs(alldev).max():.3%}, chi2/n {np.mean(allz**2):.2f}, max|z| {np.abs(allz).max():.2f}')
print('\n'.join(out)); open(P/'msd_agreement.txt', 'w').write('\n'.join(out)+'\n')
