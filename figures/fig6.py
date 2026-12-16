"""Fig. 6 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting': nonmonotonic regimes.
(a) (omega/r, u0z) plane under complete resetting: u0z^star(omega/r) (black, closed form; MSD maximum in D_r below it,
    onset omega/r = 1/sqrt(1+sqrt 2)) and u0z^K(omega/r) (orange; K^st maximum in D_r below it) from the moment
    hierarchy at r=1, v0=10, D/v0^2 = 0.01 (solid) and 0.1 (dashed).
(b) (a, u0z) plane at omega/r=2.5: a^star(u0z) (black, closed form) and a^K(u0z) (orange, moment hierarchy).
Data: data/theory/phase2.npz (theory/phase2.py), data/theory/phase_b_bis.npz (theory/phase_b.py).
Usage (repo root): python figures/fig6.py   ->  figures/output/fig6.{pdf,png}
"""
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
TH = REPO / 'data' / 'theory'
OUT = REPO / 'figures' / 'output'
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MultipleLocator, FixedLocator, FuncFormatter
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
rK = np.load(TH / 'phase2.npz')['uK']        # columns D, omega/r, u0z^K
def ustar(al):
    v = (al**4+2*al**2-1)/(4*al**4+6*al**2)
    return np.sqrt(np.clip(v, 0, None))
al = np.logspace(-1, np.log10(60), 4000); us = ustar(al)
wc = 1/np.sqrt(1+np.sqrt(2))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.55)); fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.97, wspace=0.22)
ax.fill_between(al, 0, us, color='0.5', alpha=0.18, lw=0, zorder=0)
ax.plot(al, us, color='k', lw=1.25, zorder=3)
for D, ls in ((1.0, '-'), (10.0, '--')):
    s = rK[rK[:, 0] == D]; s = s[np.argsort(s[:, 1])]
    w, u = s[:, 1], s[:, 2]
    i0 = np.argmax(u > 0)
    if i0 > 0: w = np.r_[w[i0-1], w[i0:]]; u = np.r_[0, u[i0:]]   # start at onset
    ax.plot(w, u, color='#D55E00', ls=ls, lw=1.25, zorder=3)
ax.axvline(2.5, ymax=0.9, color='0.55', lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
ax.set_xscale('log'); ax.set_xlim(0.1, 60); ax.set_ylim(0, 1.0)
ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6)
ax.set_xlabel(r'$\omega/r$', labelpad=2); ax.set_ylabel(r'$u_{0z}$', labelpad=3)
ax.text(10.0, 0.25, r'$\langle\mathbf{r}^{2}\rangle^{\rm st}$ and $\mathcal{K}^{\rm st}$' '\nnonmonotonic', fontsize=7.5, ha='center', va='center')
ax.text(1.3, 0.66, r'only $\mathcal{K}^{\rm st}$', fontsize=7.5, ha='center', va='center', color='#D55E00')
ax.text(12.0, 0.915, 'both monotonic', fontsize=7.5, ha='center', va='center', color='0.25')
ax.annotate(r'$u_{0z}^{\star}$', xy=(22, ustar(22)), xytext=(22, 0.38), fontsize=8, ha='center',
            arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
ax.annotate(r'$u_{0z}^{\mathcal{K}}$', xy=(1.15, 0.84), xytext=(0.62, 0.72), fontsize=8, ha='center', color='#D55E00',
            arrowprops=dict(arrowstyle='-', lw=0.5, color='#D55E00'))
ax.text(wc*1.04, 0.012, r'$0.644$', fontsize=6.5, ha='left', va='bottom', color='k')
from matplotlib.lines import Line2D
h = [Line2D([], [], color='#D55E00', ls='-', lw=1.25), Line2D([], [], color='#D55E00', ls='--', lw=1.25)]
ax.legend(h, [r'$D/v_0^2=0.01$', r'$D/v_0^2=0.1$'], loc='lower left', bbox_to_anchor=(0.0, 0.36), frameon=False, fontsize=7.5,
          handlelength=2.2, labelspacing=0.3)
ax.text(0.02, 0.98, '(a)', transform=ax.transAxes, ha='left', va='top', fontsize=9)
# ---- panel (b): a-u0z at omega/r=2.5 ----
x = np.logspace(-4, 3, 20000); W = 2.5
def astar(u):
    F = (W**2*(u**2+2*x)+(2*x+1)**2*(6*x+1))/((W**2+(2*x+1)**2)*(2*x+1)*(6*x+1))
    L = u**2/(1+2*x)**2+(1-u**2)/((1+2*x)**2+W**2)
    dF, dL = np.gradient(F, x), np.gradient(L, x)
    if dF.max() <= 0: return np.nan
    k = np.max(dF/(-dL)); return k/(1+k)
ub = np.linspace(0, ustar(W)-1e-6, 400); ab = np.array([astar(u) for u in ub])
ub = np.r_[ub, ustar(W)]; ab = np.r_[ab, 0.0]
bx.fill_betweenx(ub, 0, ab, color='0.5', alpha=0.18, lw=0, zorder=0)
bx.plot(ab, ub, color='k', lw=1.25, zorder=3)
G = np.load(TH / 'phase_b_bis.npz')['aK']     # columns D, u0z, a^K
uK0 = {1.0: 0.8196, 10.0: 0.7992}   # u0z^K at a=0, omega/r=2.5 (panel (a))
for D, ls in ((1.0, '-'), (10.0, '--')):
    s_ = G[(G[:, 0] == D) & np.isfinite(G[:, 2])]; s_ = s_[np.argsort(s_[:, 1])]
    bx.plot(np.r_[s_[:, 2], 0.0], np.r_[s_[:, 1], uK0[D]], color='#D55E00', ls=ls, lw=1.25, zorder=3)
bx.set_xlim(0, 1); bx.set_ylim(0, 1)
for t in (bx,):
    t.xaxis.set_major_locator(MultipleLocator(0.2)); t.xaxis.set_minor_locator(MultipleLocator(0.05))
    t.yaxis.set_major_locator(MultipleLocator(0.2)); t.yaxis.set_minor_locator(MultipleLocator(0.05))
    t.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
    t.tick_params(which='major', length=3); t.tick_params(which='minor', length=1.6)
bx.set_xlabel(r'$a$', labelpad=2); bx.set_ylabel(r'$u_{0z}$', labelpad=3)
bx.text(0.02, 0.98, '(b)', transform=bx.transAxes, ha='left', va='top', fontsize=9)
bx.text(0.98, 0.98, r'$\omega/r=2.5$', transform=bx.transAxes, ha='right', va='top', fontsize=7.5)
bx.text(0.25, 0.2, r'$\langle\mathbf{r}^{2}\rangle^{\rm st}$ and $\mathcal{K}^{\rm st}$' '\nnonmonotonic', fontsize=7.5, ha='center', va='center')
bx.text(0.25, 0.64, r'only $\mathcal{K}^{\rm st}$', fontsize=7.5, ha='center', va='center', color='#D55E00')
bx.text(0.78, 0.64, 'both monotonic', fontsize=7.5, ha='center', va='center', color='0.25')
bx.annotate(r'$a^{\star}$', xy=(astar(0.3), 0.3), xytext=(0.88, 0.36), fontsize=8, ha='center', arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
bx.text(0.71, 0.13, r'only $\langle\mathbf{r}^{2}\rangle^{\rm st}$', fontsize=7.5, ha='center', va='center')
bx.annotate(r'$a^{\mathcal{K}}$', xy=(0.482, 0.5), xytext=(0.6, 0.5), fontsize=8, ha='center', va='center', color='#D55E00', arrowprops=dict(arrowstyle='-', lw=0.5, color='#D55E00'))
print('astar(0)', astar(0.0), 'astar(0.3)', astar(0.3), 'ustar(2.5)', ustar(W))
OUT.mkdir(exist_ok=True)
for ext, kw in (('pdf', {}), ('png', {'dpi': 600})):
    fig.savefig(OUT / f'fig6.{ext}', bbox_inches='tight', pad_inches=0.02, **kw)
print('u*max', us.max(), al[us.argmax()])
