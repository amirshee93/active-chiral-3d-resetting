"""Figure 6 (fig:phase): nonmonotonic regimes of Kst and of the MSD in the (omega/r, u0z) plane.

 - u0z*(omega/r): MSD maximum in D_r exists below this curve (exact; independent of D, v0).
 - u0z^K(omega/r): largest alignment at which Kst(D_r) has an interior maximum above
   Kst(D_r -> 0). Hierarchy at r=1, v0=10, D/v0^2 = 0.01 (solid) and 0.1 (dashed).
   The curves sit at u0z = 1 for omega/r below about 0.68 (0.49 at D/v0^2 = 0.1):
   the maximum exists at every alignment, including the torque-free particle.
 - hatched: additional local maximum of Kst at D/v0^2 = 0.01, prominence > 1e-3,
   for u0z above u2(omega/r). The region starts near omega/r ≈ 0.7.

Data: data/theory/phase2.npz (theory/phase2.py). Columns of uK are
(omega/r, D, u0z^K, small-D_r slope cross-check). u2 rows are (omega/r, D, u2).
Usage: python figures/fig6.py [--phase data/theory/phase2.npz] [--out figures/output]
"""
import argparse
from pathlib import Path
import numpy as np
from kst_style import apply_rc, style, save
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MultipleLocator, FixedLocator, FuncFormatter
from matplotlib.lines import Line2D

def ustar(al):
    return np.sqrt(np.clip((al**4 + 2 * al**2 - 1) / (4 * al**4 + 6 * al**2), 0, None))

def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', type=Path, default=repo / 'data' / 'theory' / 'phase2.npz')
    p.add_argument('--out', type=Path, default=repo / 'figures' / 'output')
    A = p.parse_args()
    apply_rc()
    Z = np.load(A.phase)
    rK, U2 = Z['uK'], Z['u2']
    al = np.logspace(-1, np.log10(60), 4000)
    us = ustar(al)
    wc = 1 / np.sqrt(1 + np.sqrt(2))
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.97)
    ax.fill_between(al, 0, us, color='0.5', alpha=0.18, lw=0, zorder=0)
    ax.plot(al, us, color='k', lw=1.25, zorder=3)
    for D, ls in ((1.0, '-'), (10.0, '--')):
        s = rK[np.isclose(rK[:, 1], D)]
        s = s[np.argsort(s[:, 0])]
        ax.plot(s[:, 0], s[:, 2], color='#D55E00', ls=ls, lw=1.25, zorder=3, clip_on=False)
    s = U2[np.isclose(U2[:, 1], 1.0) & np.isfinite(U2[:, 2]) & (U2[:, 2] < 1)]
    s = s[np.argsort(s[:, 0])]
    w2 = np.r_[s[0, 0], s[:, 0]]
    u2 = np.r_[1.0, s[:, 2]]
    ax.fill_between(w2, u2, 1.0, facecolor='none', edgecolor='#D55E00', hatch='//////', lw=0, zorder=2)
    ax.plot(w2, u2, color='#D55E00', lw=0.6, zorder=3)
    ax.axvline(2.5, ymax=0.9, color='0.55', lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
    ax.set_xscale('log'); ax.set_xlim(0.1, 60); ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    style(ax)
    ax.set_xlabel(r'$\omega/r$', labelpad=2); ax.set_ylabel(r'$u_{0z}$', labelpad=3)
    ax.text(4.0, 0.30, r'$\langle\mathbf{r}^{2}\rangle$ and $\mathcal{K}^{\rm st}$' '\nnonmonotonic',
            fontsize=7.5, ha='center', va='center')
    ax.text(0.30, 0.55, r'only $\mathcal{K}^{\rm st}$', fontsize=7.5, ha='center', va='center', color='#D55E00')
    ax.text(30, 0.955, r'local $\mathcal{K}^{\rm st}$ max', fontsize=7, ha='right', va='center', color='#D55E00',
            bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
    ax.annotate(r'$u_{0z}^{\star}$', xy=(22, ustar(22)), xytext=(22, 0.36), fontsize=8, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
    ax.annotate(r'$u_{0z}^{\mathcal{K}}$', xy=(1.2, 0.86), xytext=(0.5, 0.75), fontsize=8, ha='center',
                color='#D55E00', arrowprops=dict(arrowstyle='-', lw=0.5, color='#D55E00'))
    ax.text(wc * 1.04, 0.012, r'$0.644$', fontsize=6.5, ha='left', va='bottom', color='k')
    h = [Line2D([], [], color='#D55E00', ls='-', lw=1.25), Line2D([], [], color='#D55E00', ls='--', lw=1.25)]
    ax.legend(h, [r'$D/v_0^2=0.01$', r'$D/v_0^2=0.1$'], loc='lower right', bbox_to_anchor=(1.0, 0.04),
              frameon=False, fontsize=7.5, handlelength=2.2, labelspacing=0.3)
    save(fig, A.out / 'fig6')
    print('wrote', A.out / 'fig6.pdf', 'u* max', us.max())

if __name__ == '__main__':
    main()
