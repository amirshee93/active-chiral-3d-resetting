"""Figure 3 (labels fig:partial / fig:astar): partial resetting (r,u)->(a r,u0), 2x2.
(a) MSD vs a at D_r=0.5 for u0z=0,0.5,1          [old Fig. 2(c)]
(b) MSD vs D_r at u0z=0 for a=0,0.3,0.6,0.9      [old Fig. 2(d)]   r=1, omega=2.5, D=1, v0=10
(c) a*(u0z) for omega/r=1,2.5,10 at D=0          [old Fig. 3(a)]
(d) normalized MSD vs D_r, D=0, three (u0z,a)   [old Fig. 3(b)]
Data: data/partial (slurm/partial, VACC job 5576320) and data/astar (slurm/astar, VACC job 5576632),
both from simulation/partial_reset_sim.py via analysis/collect_partial.py. Theory and data handling are
imported from msd_partial_common.py and astar_common.py.
Usage: python figures/fig3.py [--data-dir data] [--output-dir figures/output] No header strip (info in caption).
Colours: u0z=0/0.5/1 blue/green/vermillion as everywhere; a=0.9 extra series pink dash-dot;
the three (u0z,a) cases in (c),(d) use black / orange / sky blue so they are not confused with u0z colours."""
import os, sys
sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', '/tmp/active3d-fig1-mpl')
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, MultipleLocator
sys.path.insert(0, str(Path(__file__).resolve().parent))
import msd_partial_common as P2
import astar_common as P3
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
OUTDEF = REPO / 'figures' / 'output'

COL = ['#0072B2', '#009E73', '#D55E00']; LS = ['-', '--', ':']; MK = ['o', 's', '^']
CASES = [(0.3, 0.5, 'k', 'o', '-'), (0.3, 0.9, '#E69F00', 's', '--'), (0.0, 0.9, '#56B4E9', '^', '-.')]

def label(ax, k):
    ax.text(0.95, 0.94, f'({chr(97+k)})', transform=ax.transAxes, ha='right', va='top', fontsize=9.5, fontweight='bold')

def main():
    p = argparse.ArgumentParser(); p.add_argument('--output-dir', type=Path, default=OUTDEF)
    p.add_argument('--data-dir', type=Path, default=DATA)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    P2.checks()
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.linewidth': 0.6})
    fig, axs = plt.subplots(2, 2, figsize=(7.05, 5.3))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.085, top=0.985, wspace=0.27, hspace=0.30)
    axes = axs.ravel(); dev = []
    pdir = args.data_dir/'partial'
    # (a)
    ax = axes[0]; aa = np.linspace(0, 0.95, 1001)
    for uz, c, l in zip([0., .5, 1.], COL, LS):
        ax.plot(aa, P2.msd_partial(0.5, 1, 2.5, 1, 10, uz, aa), color=c, ls=l, lw=1.25)
    ax.set_yscale('log'); P2.style_axis(ax)
    ax.set_xlim(-0.02, 0.97); ax.set_ylim(40, 3e4); ax.set_xticks([0, .2, .4, .6, .8]); ax.set_xlabel(r'$a$', labelpad=2)
    for uz, c, m in zip([0., .5, 1.], COL, MK):
        d = P2.load_partial(pdir/f'full_vs_a_Dr=0.5_uz0={uz:.1f}.dat'); x, y, e = d[:, 0], d[:, 1], d[:, 2]
        th = P2.msd_partial(0.5, 1, 2.5, 1, 10, uz, x); assert np.allclose(th, d[:, 8], rtol=1e-5)
        P2.sim_symbols(ax, x, y, e, c, m); dev.append(('3(a)', uz, np.max(abs(y/th-1)), np.max(abs(y-th)/e)))
        var = d[:, 5]; dev.append(('3(a) var(1-a^2) spread', uz, var.max()/var.min()-1, 0))
    h = [Line2D([], [], color=c, ls=s, lw=1.25, marker=m, ms=3.5, mfc='white', mew=0.75) for c, s, m in zip(COL, LS, MK)]
    lg = ax.legend(h, [rf'$u_{{0z}}={u:g}$' for u in (0, .5, 1)], loc='upper left', frameon=False, fontsize=8,
                   handlelength=2.3, labelspacing=0.45, title=r'$D_r=0.5$', title_fontsize=8); lg._legend_box.align = 'left'
    label(ax, 0)
    # (b)
    ax = axes[1]; C4 = COL+['#CC79A7']; L4 = LS+['-.']; M4 = MK+['D']; xx = np.geomspace(0.01, 100, 1500)
    for a, c, l in zip([0, .3, .6, .9], C4, L4):
        ax.plot(xx, P2.msd_partial(xx, 1, 2.5, 1, 10, 0., a), color=c, ls=l, lw=1.25)
    ax.set_xscale('log'); ax.set_yscale('log'); P2.style_axis(ax)
    ax.set_xlim(0.0085, 118); ax.set_ylim(4, 4000); ax.set_xlabel(r'$D_r$', labelpad=2)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    for a, c, m in zip([0, .3, .6, .9], C4, M4):
        d = P2.load_partial(pdir/f'full_vs_Dr_partial_a={a:g}_uz0=0.0.dat'); x, y, e = d[:, 0], d[:, 1], d[:, 2]
        th = P2.msd_partial(x, 1, 2.5, 1, 10, 0., a); assert np.allclose(th, d[:, 8], rtol=1e-5)
        P2.sim_symbols(ax, x, y, e, c, m, ms=3.5 if m != 'D' else 3.0); dev.append(('3(b)', a, np.max(abs(y/th-1)), np.max(abs(y-th)/e)))
    h = [Line2D([], [], color=c, ls=s, lw=1.25, marker=m, ms=3.5 if m != 'D' else 3.0, mfc='white', mew=0.75) for c, s, m in zip(C4, L4, M4)]
    lg = ax.legend(h, [rf'$a={a:g}$' for a in (0, .3, .6, .9)], loc='lower left', ncol=2, columnspacing=1.2, frameon=False,
                   fontsize=8, handlelength=2.3, labelspacing=0.45, title=r'$u_{0z}=0$', title_fontsize=8); lg._legend_box.align = 'left'
    label(ax, 1)
    # (c)
    ax = axes[2]; uu = np.linspace(0, 1, 401); als = [1.0, 2.5, 10.0]
    curves = {al: np.array([P3.astar(al, u) for u in uu]) for al in als}
    P3.checks(uu, curves, verbose=False)
    lsa = {1.0: '--', 2.5: '-', 10.0: ':'}; lwa = {1.0: 1.2, 2.5: 1.4, 10.0: 1.4}
    ax.fill_between(np.r_[-0.02, uu], 0, np.r_[curves[2.5][0], curves[2.5]], color='0.5', alpha=0.15, lw=0, zorder=0)
    for al in als: ax.plot(uu, curves[al], color='k', ls=lsa[al], lw=lwa[al], zorder=2)
    for uz, a, c, m, _ in CASES:
        below = a < P3.astar(2.5, uz)
        ax.plot(uz, a, ls='none', marker=m, ms=5, mec=c, mfc=c if below else 'white', mew=1.0, zorder=4, clip_on=False)
    P3.style_axis(ax); ax.set_xlim(-0.02, 1.0); ax.set_ylim(0, 1.0)
    for axis in (ax.xaxis, ax.yaxis): axis.set_major_locator(MultipleLocator(0.2)); axis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r'$u_{0z}$', labelpad=2); ax.set_ylabel(r'$a^{\star}$', labelpad=3)
    ax.text(0.165, 0.70, 'nonmonotonic', fontsize=8, color='0.15', ha='center', va='center', style='italic')
    ax.text(0.72, 0.30, 'monotonic', fontsize=8, color='0.35', ha='center', va='center', style='italic')
    ax.legend([Line2D([], [], color='k', ls=lsa[al], lw=lwa[al]) for al in als], [rf'$\omega/r={al:g}$' for al in als],
              loc='upper right', bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=8, handlelength=2.3, labelspacing=0.4)
    label(ax, 2)
    # (d)
    ax = axes[3]; G = P3.G
    for uz, a, c, m, l in CASES:
        ax.plot(xx, G(xx, 2.5, uz, a)/G(0.0, 2.5, uz, a), color=c, ls=l, lw=1.25, zorder=2)
    ax.axhline(1.0, color='0.6', lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_xscale('log'); P3.style_axis(ax); ax.set_xlim(0.0085, 118); ax.set_ylim(0, 1.15)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r'$D_r$', labelpad=2)
    ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}(D_r)\,/\,\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}(0)$', labelpad=3)
    for uz, a, c, m, l in CASES:
        d = P3.load_partial(args.data_dir/'astar'/f'full_vs_Dr_partial_a={a:g}_uz0={uz:.1f}.dat'); x, y, e = d[:, 0], d[:, 1], d[:, 2]
        th = P3.msd_partial(x, 1, 2.5, 0., 10, uz, a); assert np.allclose(th, d[:, 8], rtol=1e-5)
        nrm = 2*100/(1-a**2)*G(0.0, 2.5, uz, a)
        P3.sim_symbols(ax, x, y/nrm, e/nrm, c, m); dev.append(('3(d)', (uz, a), np.max(abs(y/th-1)), np.max(abs(y-th)/e)))
    ax.legend([Line2D([], [], color=c, ls=s, lw=1.25, marker=m, ms=3.5, mfc='white', mew=0.75) for _, _, c, m, s in CASES],
              [rf'$u_{{0z}}={uz:g},\ a={a:g}$' for uz, a, _, _, _ in CASES], loc='lower left', frameon=False, fontsize=8,
              handlelength=2.3, labelspacing=0.4)
    label(ax, 3)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 600})):
        fig.savefig(args.output_dir/f'fig3_partial_final_rev.{ext}', bbox_inches='tight', pad_inches=0.025, **kw)
    for row in dev: print(f'{row[0]} {row[1]}: max|rel dev| {row[2]:.3%}  max|z| {row[3]:.2f}')

if __name__ == '__main__': main()
