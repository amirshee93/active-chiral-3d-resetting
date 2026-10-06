"""Figure 4 (fig:kurtosis_complete): steady excess kurtosis Kst under complete resetting.
Curves: moment hierarchy, data/theory/theory_kurtosis.npz (theory/theory_grids.py).
Symbols: exact steady-state samples, data/kurtosis_active (analysis/collect_kurtosis_active.py),
drawn only when those files are present.
Kst = <r^4>/mu4 - 1 (JCP). The reference line is the large-D_r value 1, not 5/3.
Usage: python figures/fig4.py [--theory ...] [--data-dir ...] [--out figures/output]
"""
import argparse
from pathlib import Path
import numpy as np
from kst_style import C, LS, MK, KL, apply_rc, style, label, logx, sims, save
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator

def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--theory', type=Path, default=repo / 'data' / 'theory' / 'theory_kurtosis.npz')
    p.add_argument('--data-dir', type=Path, default=repo / 'data' / 'kurtosis_active')
    p.add_argument('--out', type=Path, default=repo / 'figures' / 'output')
    A = p.parse_args()
    apply_rc()
    T = np.load(A.theory)
    dd = A.data_dir

    fig = plt.figure(figsize=(7.05, 2.45))
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.925, bottom=0.17, top=0.97, wspace=0.30,
                          width_ratios=[1, 1, 1.08])
    YL = (0, 2.3)
    ax = fig.add_subplot(gs[0]); logx(ax)
    ax.axhline(1, color='0.55', lw=0.6, ls=(0, (4, 2)), zorder=1)
    for i, u in enumerate((0, 0.5, 1)):
        ax.plot(T['Dr'], T['K_Dr_uz'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        sims(ax, dd / f'K_vs_Dr_a=0_uz0={u:g}.dat', C[i], MK[i])
    ax.text(3e-3, 0.96, r'$1$', color='0.4', fontsize=7.5, ha='center', va='top')
    ax.set_xlim(1e-4, 100); ax.set_ylim(*YL)
    ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(KL, labelpad=2)
    h = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4, mfc='white', mew=0.75)
         for i in range(3)]
    ax.legend(h, [rf'$u_{{0z}}={u:g}$' for u in (0, 0.5, 1)], loc='lower right', bbox_to_anchor=(1.0, 0.04),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 0)

    ax = fig.add_subplot(gs[1])
    ax.axhline(1, color='0.55', lw=0.6, ls=(0, (4, 2)), zorder=1)
    for i, d in enumerate((0.01, 0.5, 2.0)):
        ax.plot(T['uz'], T['K_uz_Dr'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        sims(ax, dd / f'K_vs_uz0_Dr={d:g}.dat', C[i], MK[i])
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(*YL)
    ax.xaxis.set_major_locator(MultipleLocator(0.2)); ax.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r'$u_{0z}$', labelpad=1); ax.set_ylabel(KL, labelpad=2)
    ax.legend(h, [rf'$D_r={d:g}$' for d in (0.01, 0.5, 2)], loc='upper right', bbox_to_anchor=(1.0, 1.0),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 1, x=0.05, ha='left')

    ax = fig.add_subplot(gs[2]); logx(ax)
    X, Y, Z = T['map_Dr'], T['map_uz'], T['map_K']
    pc = ax.pcolormesh(X, Y, Z, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.05),
                       shading='gouraud', rasterized=True)
    cs = ax.contour(X, Y, Z, levels=[1.0], colors='k', linewidths=0.8)
    ax.clabel(cs, fmt={1.0: r'$1$'}, fontsize=6.5, manual=[(1.5e-3, 0.3)])
    ax.contour(X, Y, Z, levels=[0.5, 1.5, 1.8], colors='k', linewidths=0.35, alpha=0.5)
    rk, rm = T['ridge_K'], T['ridge_msd']
    rk = rk[np.isfinite(rk[:, 1])]
    ax.plot(rk[:, 1], rk[:, 0], color='k', ls='--', lw=1.0)
    ax.plot(rm[:, 1], rm[:, 0], color='k', ls=':', lw=1.2)
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for val, nm in ((float(T['uzK']), r'$u_{0z}^{\mathcal{K}}$'), (float(T['uzstar']), r'$u_{0z}^{\star}$')):
        ax.plot([1.0, 1.035], [val, val], transform=tr, color='k', ls='-', lw=0.8, clip_on=False)
        ax.text(1.04, val, nm, transform=tr, fontsize=7, va='center', ha='left')
    ax.set_xlim(1e-4, 100); ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(r'$u_{0z}$', labelpad=2)
    hh = [Line2D([], [], color='k', ls='--', lw=1.0), Line2D([], [], color='k', ls=':', lw=1.2)]
    ax.legend(hh, [r'max of $\mathcal{K}^{\rm st}$', r'max of $\langle\mathbf{r}^2\rangle$'], loc='upper right',
              frameon=True, framealpha=0.85, edgecolor='none', fontsize=6.5, handlelength=2.0,
              borderpad=0.3, labelspacing=0.25)
    style(ax); label(ax, 2, x=0.04, y=0.96, ha='left', box=True)
    cax = fig.add_axes([0.958, 0.17, 0.011, 0.80])
    cb = fig.colorbar(pc, cax=cax, ticks=[0, 0.5, 1, 1.5, 2])
    cb.ax.tick_params(direction='in', length=2, width=0.5, labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(KL, fontsize=8, pad=3)
    save(fig, A.out / 'fig4')
    print('wrote', A.out / 'fig4.pdf', 'map range', float(Z.min()), float(Z.max()), 'uzK', float(T['uzK']))

if __name__ == '__main__':
    main()
