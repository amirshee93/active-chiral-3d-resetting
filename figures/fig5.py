"""Figure 5 (fig:kurtosis_partial) of the paper -> fig5_final.{pdf,png}.  (Draft script make_fig45_merged.py.)
It also draws fig4_merged, an earlier version of Fig. 4; the paper uses figures/fig4.py for Fig. 4.
Inputs: data/theory/theory_kurtosis.npz (theory/theory_grids.py), data/kurtosis_limits (Fig. 5(a) symbols,
analysis/collect_kurtosis.py), data/kurtosis_active (analysis/collect_kurtosis_active.py).
Usage: python figures/fig5.py [--out figures/output]
fig4_merged: complete resetting (a=0): (a) K vs D_r, (b) K vs u0z, (c) map K(D_r,u0z).
fig5_merged: partial resetting: (a) closed limits + Langevin (existing data),
             (b) K vs a at D_r=0.5, (c) K vs D_r at u0z=0 for several a.
Curves: steady moment hierarchy (hierarchy.py, cached in theory_kurtosis.npz).
Langevin symbols are drawn only where data files exist in --data-dir; otherwise the
panel is tagged 'Langevin pending' and the planned sampling points are ticked on the axis.
Expected future files (collect script output, columns  x K K_err ...):
  K_vs_Dr_a=0_uz0=<u>.dat (u=0,0.5,1), K_vs_uz0_Dr=<d>.dat (d=0.01,0.5,2),
  K_vs_a_Dr=0.5_uz0=<u>.dat, K_vs_Dr_a=<a>_uz0=0.dat (a=0.3,0.6,0.9)
"""
import argparse, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator, LogLocator, NullFormatter

C = ['#0072B2', '#009E73', '#D55E00', '#CC79A7']
LS = ['-', '--', ':', '-.']
MK = ['o', 's', '^', 'D']
GRID_DR = np.array([0.01, 0.01931, 0.03728, 0.07197, 0.1389, 0.2683, 0.5179, 1.0, 1.931,
                    3.728, 7.197, 13.89, 26.83, 51.79, 100.0])
GRID_UZ = np.linspace(0, 1, 11)
GRID_A = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
K_BAL = lambda a: 6/((1+a**2)*(1+a+a**2)) - 5/3
K_PAS = lambda a: 5*(1-a**2)/(3*(1+a**2))

def style(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
    ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6)

def label(ax, k, x=0.95, y=0.94, ha='right', box=False):
    kw = dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85) if box else None
    ax.text(x, y, f'({chr(97+k)})', transform=ax.transAxes, ha=ha, va='top',
            fontsize=9.5, fontweight='bold', bbox=kw, zorder=10)

def logx(ax):
    ax.set_xscale('log'); ax.xaxis.set_major_locator(LogLocator(10, numticks=10))
    ax.xaxis.set_minor_locator(LogLocator(10, subs=np.arange(2, 10)*.1, numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())

def pending(ax, xs, txt='Langevin: pending', loc=(0.04, 0.05), ha='left'):
    """Planned sampling abscissae as small red ticks on the bottom axis + tag."""
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot(xs, np.full(len(xs), 0.0), transform=tr, ls='none', marker='|', ms=5, mew=0.8,
            color='red', clip_on=False, zorder=6)
    ax.text(*loc, txt, transform=ax.transAxes, color='red', fontsize=6.5, ha=ha, va='bottom',
            style='italic', zorder=7)

def sims(ax, path, col, mk):
    if path is None or not Path(path).exists(): return False
    d = np.loadtxt(path); x, K, Ke = d[:, 0], d[:, 1], d[:, 2]
    ax.errorbar(x, K, yerr=Ke, ls='none', marker=mk, ms=3.6 if mk != 'D' else 3.0, mfc='white',
                mec=col, ecolor=col, mew=0.75, elinewidth=0.6, capsize=1.0, zorder=4)
    for art in ax.containers[-1].get_children(): art.set_clip_on(False)
    return True

def main():
    p = argparse.ArgumentParser()
    repo = Path(__file__).resolve().parents[1]
    p.add_argument('--theory', type=Path, default=repo/'data'/'theory'/'theory_kurtosis.npz')
    p.add_argument('--limits-dir', type=Path, default=repo/'data'/'kurtosis_limits')
    p.add_argument('--data-dir', type=Path, default=repo/'data'/'kurtosis_active')
    p.add_argument('--out', type=Path, default=repo/'figures'/'output')
    A = p.parse_args(); A.out.mkdir(parents=True, exist_ok=True)
    T = np.load(A.theory)
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
        'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
    dd = A.data_dir

    # ======================================================== Fig. 4 (complete resetting)
    fig = plt.figure(figsize=(7.05, 2.45))
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.925, bottom=0.17, top=0.97, wspace=0.30,
                          width_ratios=[1, 1, 1.08])
    ax = fig.add_subplot(gs[0]); logx(ax)
    ax.axhline(5/3, color='0.55', lw=0.6, ls=(0, (4, 2)), zorder=1)
    have = False
    for i, u in enumerate((0, 0.5, 1)):
        ax.plot(T['Dr'], T['K_Dr_uz'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        have |= sims(ax, dd/f'K_vs_Dr_a=0_uz0={u:g}.dat', C[i], MK[i])
    if not have: pending(ax, GRID_DR, loc=(0.04, 0.05))
    ax.text(0.3, 5/3 - 0.07, r'$5/3$', color='0.4', fontsize=7.5, ha='center', va='top')
    ax.set_xlim(0.01, 100); ax.set_ylim(0, 4.6)
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(r'$\mathcal{K}$', labelpad=2)
    h = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4, mfc='white', mew=0.75) for i in range(3)]
    ax.legend(h, [rf'$u_{{0z}}={u:g}$' for u in (0, 0.5, 1)], loc='lower right', bbox_to_anchor=(1.0, 0.04),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 0)

    ax = fig.add_subplot(gs[1])
    ax.axhline(5/3, color='0.55', lw=0.6, ls=(0, (4, 2)), zorder=1)
    have = False
    for i, d in enumerate((0.01, 0.5, 2.0)):
        ax.plot(T['uz'], T['K_uz_Dr'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        have |= sims(ax, dd/f'K_vs_uz0_Dr={d:g}.dat', C[i], MK[i])
    if not have: pending(ax, GRID_UZ, loc=(0.96, 0.05), ha='right')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 4.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.2)); ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r'$u_{0z}$', labelpad=1); ax.set_ylabel(r'$\mathcal{K}$', labelpad=2)
    ax.legend(h, [rf'$D_r={d:g}$' for d in (0.01, 0.5, 2)], loc='upper left', bbox_to_anchor=(0.0, 1.0),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 1)

    ax = fig.add_subplot(gs[2]); logx(ax)
    X, Y, Z = T['map_Dr'], T['map_uz'], T['map_K']
    norm = TwoSlopeNorm(vmin=0.0, vcenter=5/3, vmax=4.4)
    pc = ax.pcolormesh(X, Y, Z, cmap='RdBu_r', norm=norm, shading='gouraud', rasterized=True)
    cs = ax.contour(X, Y, Z, levels=[5/3], colors='k', linewidths=0.8)
    ax.clabel(cs, fmt={5/3: r'$5/3$'}, fontsize=6.5, manual=[(0.03, 0.15)])
    cs2 = ax.contour(X, Y, Z, levels=[1, 2.5, 3.0, 3.5], colors='k', linewidths=0.35, alpha=0.5)
    rk, rm = T['ridge_K'], T['ridge_msd']
    ax.plot(rk[:, 1], rk[:, 0], color='k', ls='--', lw=1.0)
    ax.plot(rm[:, 1], rm[:, 0], color='k', ls=':', lw=1.2)
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for val, ls_, nm in ((float(T['uzK']), '--', r'$u_{0z}^{\mathcal{K}}$'), (float(T['uzstar']), ':', r'$u_{0z}^{\star}$')):
        ax.plot([1.0, 1.035], [val, val], transform=tr, color='k', ls='-', lw=0.8, clip_on=False)
    ax.text(1.04, float(T['uzK']), r'$u_{0z}^{\mathcal{K}}$', transform=tr, fontsize=7, va='center', ha='left')
    ax.text(1.04, float(T['uzstar']), r'$u_{0z}^{\star}$', transform=tr, fontsize=7, va='center', ha='left')
    ax.set_xlim(0.01, 100); ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(r'$u_{0z}$', labelpad=2)
    hh = [Line2D([], [], color='k', ls='--', lw=1.0), Line2D([], [], color='k', ls=':', lw=1.2)]
    ax.legend(hh, [r'max of $\mathcal{K}$', r'max of $\langle\mathbf{r}^2\rangle$'], loc='upper right',
              frameon=True, framealpha=0.85, edgecolor='none', fontsize=6.5, handlelength=2.0,
              borderpad=0.3, labelspacing=0.25)
    style(ax); label(ax, 2, x=0.04, y=0.96, ha='left', box=True)
    cax = fig.add_axes([0.958, 0.17, 0.011, 0.80])
    cb = fig.colorbar(pc, cax=cax, ticks=[0, 1, 5/3, 2.5, 3.5, 4.4])
    cb.ax.set_yticklabels(['0', '1', r'$5/3$', '2.5', '3.5', '4.4'], fontsize=6.5)
    cb.ax.tick_params(direction='in', length=2, width=0.5); cb.outline.set_linewidth(0.5)
    cb.ax.set_title(r'$\mathcal{K}$', fontsize=8, pad=3)
    for ext in ('pdf', 'png'):
        fig.savefig(A.out/f'fig4_merged.{ext}', dpi=400, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

    # ======================================================== Fig. 5 (partial resetting)
    fig, axs = plt.subplots(1, 3, figsize=(7.05, 2.45))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.97, wspace=0.30)
    aa = np.linspace(0, 0.999, 600)
    # (a) closed limits with existing Langevin data (black = ballistic, gray = passive)
    ax = axs[0]
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    CBk, CPg = 'k', '0.45'
    ax.plot(aa, K_BAL(aa), color=CBk, ls='-', lw=1.25, zorder=2)
    ax.plot(aa, K_PAS(aa), color=CPg, ls='--', lw=1.25, zorder=2)
    for case, col, mk in (('ballistic', CBk, 'o'), ('passive', CPg, 's')):
        d = np.loadtxt(A.limits_dir/f'K_vs_a_{case}.dat')
        ax.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], ls='none', marker=mk, ms=3.6, mfc='white', mec=col,
                    ecolor=col, mew=0.75, elinewidth=0.6, capsize=1.0, zorder=4, clip_on=False)
    ax.set_xlim(-0.025, 1.0); ax.set_ylim(-0.85, 4.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.2)); ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r'$a$', labelpad=1); ax.set_ylabel(r'$\mathcal{K}$', labelpad=2)
    hl = [Line2D([], [], color=CBk, ls='-', lw=1.25, marker='o', ms=3.4, mfc='white', mew=0.75),
          Line2D([], [], color=CPg, ls='--', lw=1.25, marker='s', ms=3.4, mfc='white', mew=0.75)]
    ax.legend(hl, [r'ballistic', r'passive'], loc='upper right',
              bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 0)
    # (b) active, K vs a at D_r=0.5 (parameters of Fig. 2c)
    ax = axs[1]
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    ax.axhline(-2/3, color='0.55', lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.plot(aa, K_BAL(aa), color='k', ls='-', lw=0.6, alpha=0.45, zorder=2)
    ax.plot(aa, K_PAS(aa), color='0.45', ls='--', lw=0.6, alpha=0.6, zorder=2)
    have = False
    for i, u in enumerate((0, 0.5, 1)):
        ax.plot(T['a'], T['K_a_uz'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        have |= sims(ax, dd/f'K_vs_a_Dr=0.5_uz0={u:g}.dat', C[i], MK[i])
    if not have: pending(ax, GRID_A, loc=(0.04, 0.13))
    ax.text(0.02, -2/3 + 0.06, r'$-2/3$', color='0.4', fontsize=7, ha='left', va='bottom')
    ax.set_xlim(-0.025, 1.0); ax.set_ylim(-0.85, 4.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.2)); ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r'$a$', labelpad=1); ax.set_ylabel(r'$\mathcal{K}$', labelpad=2)
    h = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4, mfc='white', mew=0.75) for i in range(3)]
    ax.legend(h, [rf'$u_{{0z}}={u:g}$' for u in (0, 0.5, 1)], loc='upper right', bbox_to_anchor=(1.0, 0.86),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3, title=r'$D_r=0.5$', title_fontsize=7.5)
    style(ax); label(ax, 1)
    # (c) active, K vs D_r at u0z=0 for a=0,0.3,0.6,0.9 (parameters of Fig. 2d)
    ax = axs[2]; logx(ax)
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    have = False
    for i, a in enumerate((0, 0.3, 0.6, 0.9)):
        ax.plot(T['Dr'], T['K_Dr_a'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        ax.plot([100, 160], [K_PAS(a)]*2, color=C[i], lw=1.0, clip_on=False, zorder=3)  # D_r -> inf limit
        have |= sims(ax, dd/f'K_vs_Dr_a={a:g}_uz0=0.dat', C[i], MK[i])
    if not have: pending(ax, GRID_DR, loc=(0.04, 0.05))
    ax.set_xlim(0.01, 100); ax.set_ylim(-0.85, 4.6)
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(r'$\mathcal{K}$', labelpad=2)
    h4 = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4 if i < 3 else 3.0, mfc='white', mew=0.75) for i in range(4)]
    ax.legend(h4, [rf'$a={a:g}$' for a in (0, 0.3, 0.6, 0.9)], loc='upper right', bbox_to_anchor=(1.0, 1.0), ncol=1,
              columnspacing=0.8, frameon=False, fontsize=7.5, handlelength=2.1, labelspacing=0.3,
              title=r'$u_{0z}=0$', title_fontsize=7.5)
    style(ax); label(ax, 2, x=0.04, ha='left')
    for ext in ('pdf', 'png'):
        fig.savefig(A.out/f'fig5_final.{ext}', dpi=400, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote fig4_merged / fig5_merged (pdf, png)')

if __name__ == '__main__':
    main()
