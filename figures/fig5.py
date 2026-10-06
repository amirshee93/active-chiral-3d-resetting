"""Figure 5 (fig:kurtosis_partial): steady excess kurtosis Kst under partial resetting.
(a) closed passive and ballistic limits, plus samples from data/kurtosis_limits when present.
(b), (c) moment hierarchy (data/theory/theory_kurtosis.npz) and samples from data/kurtosis_active.
Kst -> 0 as a -> 1 in both limits (a Gaussian). There is no -2/3 line.
Usage: python figures/fig5.py [--theory ...] [--limits-dir ...] [--data-dir ...] [--out figures/output]
"""
import argparse
from pathlib import Path
import numpy as np
from kst_style import C, LS, MK, KL, apply_rc, style, label, logx, sims, save
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

K_BAL = lambda a: (1 - a)**2 * (1 + a) * (a**3 + 4 * a**2 + 4 * a + 7) / (
    (1 + a**2) * (1 + a + a**2) * (5 - 2 * a - a**2))
K_PAS = lambda a: (1 - a**2) / (1 + a**2)

def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--theory', type=Path, default=repo / 'data' / 'theory' / 'theory_kurtosis.npz')
    p.add_argument('--limits-dir', type=Path, default=repo / 'data' / 'kurtosis_limits')
    p.add_argument('--data-dir', type=Path, default=repo / 'data' / 'kurtosis_active')
    p.add_argument('--out', type=Path, default=repo / 'figures' / 'output')
    A = p.parse_args()
    apply_rc()
    T = np.load(A.theory)
    dd, dl = A.data_dir, A.limits_dir

    fig, axs = plt.subplots(1, 3, figsize=(7.05, 2.45))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.97, wspace=0.30)
    aa = np.linspace(0, 0.999, 600)
    ax = axs[0]
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    CBk, CPg = 'k', '0.45'
    ax.plot(aa, K_BAL(aa), color=CBk, ls='-', lw=1.25, zorder=2)
    ax.plot(aa, K_PAS(aa), color=CPg, ls='--', lw=1.25, zorder=2)
    sims(ax, dl / 'K_vs_a_ballistic.dat', CBk, 'o')
    sims(ax, dl / 'K_vs_a_passive.dat', CPg, 's')
    YL = (-0.08, 1.55)
    ax.set_xlim(-0.025, 1.0); ax.set_ylim(*YL)
    for a_ in axs[:2]:
        a_.xaxis.set_major_locator(MultipleLocator(0.2))
        a_.xaxis.set_minor_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r'$a$', labelpad=1); ax.set_ylabel(KL, labelpad=2)
    hl = [Line2D([], [], color=CBk, ls='-', lw=1.25, marker='o', ms=3.4, mfc='white', mew=0.75),
          Line2D([], [], color=CPg, ls='--', lw=1.25, marker='s', ms=3.4, mfc='white', mew=0.75)]
    ax.legend(hl, ['ballistic', 'passive'], loc='upper right', bbox_to_anchor=(1.0, 0.86),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3)
    style(ax); label(ax, 0)

    ax = axs[1]
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    ax.plot(aa, K_BAL(aa), color='k', ls='-', lw=0.6, alpha=0.45, zorder=2)
    ax.plot(aa, K_PAS(aa), color='0.45', ls='--', lw=0.6, alpha=0.6, zorder=2)
    for i, u in enumerate((0, 0.5, 1)):
        ax.plot(T['a'], T['K_a_uz'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        sims(ax, dd / f'K_vs_a_Dr=0.5_uz0={u:g}.dat', C[i], MK[i])
    ax.set_xlim(-0.025, 1.0); ax.set_ylim(*YL)
    ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r'$a$', labelpad=1); ax.set_ylabel(KL, labelpad=2)
    h = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4, mfc='white', mew=0.75)
         for i in range(3)]
    ax.legend(h, [rf'$u_{{0z}}={u:g}$' for u in (0, 0.5, 1)], loc='upper right', bbox_to_anchor=(1.0, 0.86),
              frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3,
              title=r'$D_r=0.5$', title_fontsize=7.5)
    style(ax); label(ax, 1)

    ax = axs[2]
    logx(ax)
    ax.axhline(0, color='0.75', lw=0.5, zorder=1)
    for i, a in enumerate((0, 0.3, 0.6, 0.9)):
        ax.plot(T['Dr'], T['K_Dr_a'][i], color=C[i], ls=LS[i], lw=1.25, zorder=3)
        ax.plot([100, 160], [K_PAS(a)] * 2, color=C[i], lw=1.0, clip_on=False, zorder=3)
        sims(ax, dd / (f'K_vs_Dr_a={a:g}_uz0=0.dat' if a > 0 else 'K_vs_Dr_a=0_uz0=0.dat'), C[i], MK[i])
    ax.set_xlim(0.01, 100); ax.set_ylim(-0.08, 2.3)
    ax.yaxis.set_major_locator(MultipleLocator(0.5)); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(KL, labelpad=2)
    h4 = [Line2D([], [], color=C[i], ls=LS[i], lw=1.25, marker=MK[i], ms=3.4 if i < 3 else 3.0,
                 mfc='white', mew=0.75) for i in range(4)]
    ax.legend(h4, [rf'$a={a:g}$' for a in (0, 0.3, 0.6, 0.9)], loc='upper right',
              bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7.5, handlelength=2.1,
              labelspacing=0.3, title=r'$u_{0z}=0$', title_fontsize=7.5)
    style(ax); label(ax, 2, x=0.04, ha='left')
    save(fig, A.out / 'fig5')
    print('wrote', A.out / 'fig5.pdf')

if __name__ == '__main__':
    main()
