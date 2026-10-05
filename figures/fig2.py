"""Figure 2 (label fig:msd): steady MSD under complete resetting, 1x2, no header strip.
(a) vs D_r for u0z=0,0.5,1: Cartesian a=0 data (slurm/partial -> data/partial, VACC job 5576320) with the
    four points 7<=D_r<=52 replaced by the dt=0.004/D_r top-up (VACC job 5581407, 5e4 trajectories).
(b) vs u0z for D_r=0.01,0.5,2: new data, VACC job 5581407, 1e5 trajectories per point.
Pooled data: data/msd_pooled/fig2{a,b}_*.dat (analysis/collect_msd.py). r=1, omega=2.5, D=1, v0=10.
Usage: python figures/fig2.py [--data-dir data/msd_pooled] [--output-dir figures/output]"""
import os, sys, argparse
os.environ.setdefault('MPLCONFIGDIR', '/tmp/active3d-fig1-mpl')
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FuncFormatter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import msd_partial_common as P2
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
OUTDEF = REPO / 'figures' / 'output'
_ap = argparse.ArgumentParser(); _ap.add_argument('--data-dir', type=Path, default=DATA / 'msd_pooled')
_ap.add_argument('--output-dir', type=Path, default=OUTDEF); ARGS = _ap.parse_args()
ARGS.output_dir.mkdir(parents=True, exist_ok=True)
PD = ARGS.data_dir
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
COL = ['#0072B2', '#009E73', '#D55E00']; LS = ['-', '--', ':']; MK = ['o', 's', '^']
fig, axs = plt.subplots(1, 2, figsize=(7.05, 2.55))
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.165, top=0.975, wspace=0.25)
for panel, ax in enumerate(axs):
    vals = [0., .5, 1.] if panel == 0 else [0.01, 0.5, 2.]
    xx = np.geomspace(0.01, 100, 1500) if panel == 0 else np.linspace(0, 1, 1001)
    for v, c, l in zip(vals, COL, LS):
        ax.plot(xx, P2.msd_ss(xx, 1, 2.5, 1, 10, v) if panel == 0 else P2.msd_ss(v, 1, 2.5, 1, 10, xx), color=c, ls=l, lw=1.25)
    ax.set_yscale('log'); P2.style_axis(ax)
    if panel == 0:
        ax.set_xscale('log'); ax.set_xlim(0.0085, 118); ax.set_ylim(6, 270); ax.set_xlabel(r'$D_r$', labelpad=2)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    else:
        ax.set_xlim(-0.025, 1.025); ax.set_ylim(30, 270); ax.set_xlabel(r'$u_{0z}$', labelpad=2)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_locator(FixedLocator([40, 60, 100, 200]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{y:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    for v, c, m in zip(vals, COL, MK):
        d = np.loadtxt(PD/(f'fig2a_uz0={v:g}.dat' if panel == 0 else f'fig2b_Dr={v:g}.dat'))
        x, y, e, th = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        ref = P2.msd_ss(x, 1, 2.5, 1, 10, v) if panel == 0 else P2.msd_ss(v, 1, 2.5, 1, 10, x)
        assert np.allclose(th, ref, rtol=1e-7)
        nb = P2.sim_symbols(ax, x, y, e, c, m)
        print(f'({"ab"[panel]}) {v:g}: n={len(x)} max|dev|={np.max(abs(y/th-1)):.3%} bars={nb}')
    ax.text(0.95, 0.94, f'({"ab"[panel]})', transform=ax.transAxes, ha='right', va='top', fontsize=9.5, fontweight='bold')
    h = [Line2D([], [], color=c, ls=s, lw=1.25, marker=m, ms=3.5, mfc='white', mew=0.75) for c, s, m in zip(COL, LS, MK)]
    ax.legend(h, [rf'$u_{{0z}}={v:g}$' if panel == 0 else rf'$D_r={v:g}$' for v in vals],
              loc='lower left' if panel == 0 else 'upper left', frameon=False, fontsize=8, handlelength=2.3, labelspacing=0.45)
for ext, kw in (('pdf', {}), ('png', {'dpi': 600})):
    fig.savefig(ARGS.output_dir / f'fig2_msd_final_rev.{ext}', bbox_inches='tight', pad_inches=0.025, **kw)
