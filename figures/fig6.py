"""Figure 6 (label fig:phase): nonmonotonic regimes in the (omega/r, u0z) plane.
 - u0z*(omega/r), Eq. (ustar): MSD maximum in D_r exists below this curve (exact; independent of D, v0).
 - u0z^K(omega/r): kurtosis maximum (positive small-D_r slope of K) exists below this curve; steady moment
   hierarchy at r=1, v0=10, D/v0^2=0.01 (solid) and 0.1 (dashed). D/v0^2=0 is within 0.005 of 0.01.
 - hatched: secondary weak maximum of K (D/v0^2=0.01), omega/r >= 9.23, u0z >= u2(omega/r); absent at 0.1.
Data: data/theory/phase2.npz (theory/phase2.py); onsets cross-checked with theory/phase_thresholds.py.
Usage: python figures/fig6.py [--phase data/theory/phase2.npz] [--output-dir figures/output]"""
import os, argparse
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/active3d-fig1-mpl')
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MultipleLocator, FixedLocator, FuncFormatter
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
OUTDEF = REPO / 'figures' / 'output'
_ap = argparse.ArgumentParser(); _ap.add_argument('--phase', type=Path, default=DATA / 'theory' / 'phase2.npz')
_ap.add_argument('--output-dir', type=Path, default=OUTDEF); ARGS = _ap.parse_args()
ARGS.output_dir.mkdir(parents=True, exist_ok=True)
Z = np.load(ARGS.phase); rK = Z['uK']; r2 = Z['u2']
def ustar(al):
    v = (al**4+2*al**2-1)/(4*al**4+6*al**2)
    return np.sqrt(np.clip(v, 0, None))
al = np.logspace(-1, np.log10(60), 4000); us = ustar(al)
wc = 1/np.sqrt(1+np.sqrt(2))
fig, ax = plt.subplots(figsize=(3.4, 2.55)); fig.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.97)
ax.fill_between(al, 0, us, color='0.5', alpha=0.18, lw=0, zorder=0)
ax.plot(al, us, color='k', lw=1.25, zorder=3)
for D, ls in ((1.0, '-'), (10.0, '--')):
    s = rK[rK[:, 0] == D]; s = s[np.argsort(s[:, 1])]
    w, u = s[:, 1], s[:, 2]
    i0 = np.argmax(u > 0); w = np.r_[w[i0-1], w[i0:]]; u = np.r_[0, u[i0:]]   # start at onset
    ax.plot(w, u, color='#D55E00', ls=ls, lw=1.25, zorder=3)
s = r2[(r2[:, 0] == 1.0) & np.isfinite(r2[:, 2])]; s = s[np.argsort(s[:, 1])]
w2 = np.r_[9.225, s[:, 1]]; u2 = np.r_[1.0, s[:, 2]]
ax.fill_between(w2, u2, 1.0, facecolor='none', edgecolor='#D55E00', hatch='//////', lw=0, zorder=2)
ax.plot(w2, u2, color='#D55E00', lw=0.6, zorder=3)
ax.axvline(2.5, ymax=0.9, color='0.55', lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
ax.set_xscale('log'); ax.set_xlim(0.1, 60); ax.set_ylim(0, 1.0)
ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6)
ax.set_xlabel(r'$\omega/r$', labelpad=2); ax.set_ylabel(r'$u_{0z}$', labelpad=3)
ax.text(4.0, 0.30, r'$\langle\mathbf{r}^{2}\rangle$ and $\mathcal{K}$' '\nnonmonotonic', fontsize=7.5, ha='center', va='center')
ax.text(1.55, 0.655, r'only $\mathcal{K}$', fontsize=7.5, ha='center', va='center', color='#D55E00')
ax.text(0.5, 0.905, 'both monotonic', fontsize=7.5, ha='center', va='center', color='0.25')
ax.text(8.3, 0.955, r'second $\mathcal{K}$ max', fontsize=7, ha='right', va='center', color='#D55E00')
ax.annotate(r'$u_{0z}^{\star}$', xy=(22, ustar(22)), xytext=(22, 0.36), fontsize=8, ha='center',
            arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
ax.annotate(r'$u_{0z}^{\mathcal{K}}$', xy=(0.42, 0.647), xytext=(0.26, 0.80), fontsize=8, ha='center', color='#D55E00',
            arrowprops=dict(arrowstyle='-', lw=0.5, color='#D55E00'))
ax.text(wc*1.04, 0.012, r'$0.644$', fontsize=6.5, ha='left', va='bottom', color='k')
ax.text(0.278/1.04, 0.012, r'$0.278$', fontsize=6.5, ha='right', va='bottom', color='#D55E00')
from matplotlib.lines import Line2D
h = [Line2D([], [], color='#D55E00', ls='-', lw=1.25), Line2D([], [], color='#D55E00', ls='--', lw=1.25)]
ax.legend(h, [r'$D/v_0^2=0.01$', r'$D/v_0^2=0.1$'], loc='lower right', bbox_to_anchor=(1.0, 0.04), frameon=False, fontsize=7.5,
          handlelength=2.2, labelspacing=0.3)
for ext, kw in (('pdf', {}), ('png', {'dpi': 600})):
    fig.savefig(ARGS.output_dir / f'fig6_phase_final_rev.{ext}', bbox_inches='tight', pad_inches=0.02, **kw)
print('u*max', us.max(), al[us.argmax()])
