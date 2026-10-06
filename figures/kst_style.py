"""Shared style for the Kst figures (Figs. 4, 5, 6 and 8)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import LogLocator, NullFormatter

C = ['#0072B2', '#009E73', '#D55E00', '#CC79A7']
LS = ['-', '--', ':', '-.']
MK = ['o', 's', '^', 'D']
KL = r'$\mathcal{K}^{\rm st}$'

def apply_rc():
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
        'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})

def style(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
    ax.tick_params(which='major', length=3)
    ax.tick_params(which='minor', length=1.6)

def label(ax, k, x=0.95, y=0.94, ha='right', box=False):
    kw = dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85) if box else None
    ax.text(x, y, rf'$\mathrm{{({chr(97 + k)})}}$', transform=ax.transAxes, ha=ha, va='top',
            fontsize=9.5, bbox=kw, zorder=10)

def logx(ax):
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(LogLocator(10, numticks=10))
    ax.xaxis.set_minor_locator(LogLocator(10, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())

def sims(ax, path, col, mk):
    path = Path(path)
    if not path.exists():
        return False
    d = np.loadtxt(path)
    x, K, Ke = d[:, 0], d[:, 1], d[:, 2]
    ax.errorbar(x, K, yerr=Ke, ls='none', marker=mk, ms=3.6 if mk != 'D' else 3.0, mfc='white',
                mec=col, ecolor=col, mew=0.75, elinewidth=0.6, capsize=1.0, zorder=4)
    for art in ax.containers[-1].get_children():
        art.set_clip_on(False)
    return True

def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'), dpi=400, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(path.with_suffix('.png'), dpi=200, bbox_inches='tight', pad_inches=0.02)
