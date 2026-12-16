"""Fig. 8 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting': steady position
distributions in the regimes of Fig. 6.
Top: locators in the Fig. 6(a) and Fig. 6(b) planes. Columns: (a) only K^st nonmonotonic at weak torque
(omega/r=0.3, u0z=0, a=0); (b) both nonmonotonic (2.5, 0, 0); (c) only K^st (2.5, 0.6, 0); (d) only <r^2>^st
(2.5, 0, 0.6); (e) both monotonic (2.5, 1, 0). Upper row |r|^2 P(|r|), lower row P(s), s = |r|/<r^2>^{1/2}, for
D_r = 1e-3, 0.1, 10; printed values are theory (<r^2>^st closed form, K^st moment hierarchy).
Data: data/fig8/histograms.npz (Langevin; simulation/renewal_samples.py + analysis/fig8_histograms.py),
data/theory/fig8_theory.json (theory/fig8_theory.py), data/theory/phase2.npz and phase_b_bis.npz (Fig. 6).
Usage (repo root): python figures/fig8.py   ->  figures/output/fig8.{pdf,png}
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FixedLocator, FuncFormatter, LogLocator, NullFormatter
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TH = json.load(open(REPO/'data'/'theory'/'fig8_theory.json'))
HG = np.load(REPO/'data'/'fig8'/'histograms.npz')     # analysis/fig8_histograms.py
OUT = REPO/'figures'/'output'

plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
    'axes.labelsize': 8.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
})

DRS = [1e-3, 0.1, 10.0]
COLS = ['#000000', '#0072B2', '#D55E00']
LS = ['-', '--', '-.']
gauss = lambda s: np.sqrt(54/np.pi)*s**2*np.exp(-1.5*s**2)

# point colours (Wong), one per column
PC = {
    'onlyK_weak': '#E69F00',
    'both':       '#0072B2',
    'onlyK':      '#009E73',
    'onlyMSD':    '#D55E00',
    'bothmono':   '#CC79A7',
}

def th_row(name, Dr):
    return next(r for r in TH[name] if abs(r['Dr']-Dr) < 1e-12)

def style(ax):
    ax.minorticks_on()
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
    ax.tick_params(which='major', length=3)
    ax.tick_params(which='minor', length=1.5)

def ustar(al):
    v = (al**4+2*al**2-1)/(4*al**4+6*al**2)
    return np.sqrt(np.clip(v, 0, None))

W = 2.5
def astar(u):
    x = np.logspace(-4, 3, 20000)
    F = (W**2*(u**2+2*x)+(2*x+1)**2*(6*x+1))/((W**2+(2*x+1)**2)*(2*x+1)*(6*x+1))
    L = u**2/(1+2*x)**2+(1-u**2)/((1+2*x)**2+W**2)
    dF, dL = np.gradient(F, x), np.gradient(L, x)
    if dF.max() <= 0:
        return np.nan
    k = np.max(dF/(-dL))
    return k/(1+k)

# ---------------- figure ----------------
fig = plt.figure(figsize=(7.25, 6.85))

# ---- Fig. 6(a) locator ----
axa = fig.add_axes([0.068, 0.788, 0.345, 0.172])
al = np.logspace(-1, np.log10(60), 4000)
us = ustar(al)
wc = 1/np.sqrt(1+np.sqrt(2))
axa.fill_between(al, 0, us, color='0.5', alpha=0.18, lw=0, zorder=0)
axa.plot(al, us, color='k', lw=1.15, zorder=3)
rK = np.load(REPO/'data'/'theory'/'phase2.npz')['uK']
s = rK[rK[:, 0] == 1.0]
s = s[np.argsort(s[:, 1])]
axa.plot(s[:, 1], s[:, 2], color='#D55E00', lw=1.15, zorder=3)
axa.axvline(2.5, ymax=0.92, color='0.55', lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
axa.set_xscale('log')
axa.set_xlim(0.1, 60)
axa.set_ylim(0, 1.0)
axa.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30]))
axa.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
axa.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
axa.xaxis.set_minor_formatter(NullFormatter())
axa.yaxis.set_major_locator(MultipleLocator(0.2))
axa.yaxis.set_minor_locator(MultipleLocator(0.05))
axa.tick_params(which='both', direction='in', top=True, right=True, width=0.6, labelsize=6.5)
axa.tick_params(which='major', length=2.4)
axa.tick_params(which='minor', length=1.2)
axa.set_xlabel(r'$\omega/r$', labelpad=0, fontsize=7.5)
axa.set_ylabel(r'$u_{0z}$', labelpad=1, fontsize=7.5)
axa.text(8.5, 0.24, r'$\langle\mathbf{r}^{2}\rangle^{\rm st}$ and $\mathcal{K}^{\rm st}$'+'\nnonmonotonic',
         fontsize=5.5, ha='center', va='center')
axa.text(0.28, 0.52, r'only $\mathcal{K}^{\rm st}$', fontsize=5.5, ha='center', va='center', color='#D55E00')
axa.text(12.0, 0.915, 'both monotonic', fontsize=5.5, ha='center', va='center', color='0.25')
axa.text(wc*1.08, 0.02, r'$0.644$', fontsize=5.5, ha='left', va='bottom', color='k')
axa.set_title('Fig. 6(a)', fontsize=8, pad=2, loc='left')

# points on 6(a): (a),(b),(c),(e)  — (d) is partial reset, only on 6(b)
pts_a = [
    ('a', 0.30, 0.00, PC['onlyK_weak'], 0.30, 0.13, 'center', 'center'),
    ('b', 2.50, 0.00, PC['both'],       4.20, 0.13, 'center', 'center'),
    ('c', 2.50, 0.60, PC['onlyK'],      4.20, 0.60, 'center', 'center'),
    ('e', 2.50, 1.00, PC['bothmono'],   4.20, 0.93, 'center', 'center'),
]
for lab, w, u, c, tx, ty, ha, va in pts_a:
    axa.plot(w, u, 'o', ms=5.5, color=c, zorder=6, mew=0.7, mec='k', clip_on=False)
    axa.text(tx, ty, rf'$({lab})$', fontsize=7, ha=ha, va=va, color=c, zorder=6,
             clip_on=False, fontweight='bold')

# ---- Fig. 6(b) locator ----
axp = fig.add_axes([0.470, 0.788, 0.280, 0.172])
ub = np.linspace(0, ustar(W)-1e-6, 400)
ab = np.array([astar(u) for u in ub])
ub = np.r_[ub, ustar(W)]; ab = np.r_[ab, 0.0]
axp.fill_betweenx(ub, 0, ab, color='0.5', alpha=0.18, lw=0, zorder=0)
axp.plot(ab, ub, color='k', lw=1.15, zorder=3)
G = np.load(REPO/'data'/'theory'/'phase_b_bis.npz')['aK']
uK0 = 0.8196
s_ = G[(G[:, 0] == 1.0) & np.isfinite(G[:, 2])]
s_ = s_[np.argsort(s_[:, 1])]
axp.plot(np.r_[s_[:, 2], 0.0], np.r_[s_[:, 1], uK0], color='#D55E00', lw=1.15, zorder=3)
axp.set_xlim(0, 1); axp.set_ylim(0, 1)
axp.xaxis.set_major_locator(MultipleLocator(0.2))
axp.yaxis.set_major_locator(MultipleLocator(0.2))
axp.xaxis.set_minor_locator(MultipleLocator(0.05))
axp.yaxis.set_minor_locator(MultipleLocator(0.05))
axp.tick_params(which='both', direction='in', top=True, right=True, width=0.6, labelsize=6.5)
axp.tick_params(which='major', length=2.4)
axp.tick_params(which='minor', length=1.2)
axp.set_xlabel(r'$a$', labelpad=0, fontsize=7.5)
axp.set_ylabel(r'$u_{0z}$', labelpad=1, fontsize=7.5)
axp.text(0.26, 0.20, r'$\langle\mathbf{r}^{2}\rangle^{\rm st}$ and $\mathcal{K}^{\rm st}$'+'\nnonmonotonic',
         fontsize=5.5, ha='center', va='center')
axp.text(0.26, 0.68, r'only $\mathcal{K}^{\rm st}$', fontsize=5.5, ha='center', va='center', color='#D55E00')
axp.text(0.78, 0.68, 'both monotonic', fontsize=5.5, ha='center', va='center', color='0.25')
axp.text(0.78, 0.18, r'only $\langle\mathbf{r}^{2}\rangle^{\rm st}$', fontsize=5.5, ha='center', va='center')
axp.set_title('Fig. 6(b)', fontsize=8, pad=2, loc='left')
axp.text(0.98, 0.98, r'$\omega/r=2.5$', transform=axp.transAxes, ha='right', va='top', fontsize=6)

pts_b = [
    ('b', 0.00, 0.00, PC['both'],     0.10, 0.08, 'left', 'center'),
    ('c', 0.00, 0.60, PC['onlyK'],    0.10, 0.60, 'left', 'center'),
    ('d', 0.60, 0.00, PC['onlyMSD'],  0.60, 0.12, 'center', 'bottom'),
    ('e', 0.00, 1.00, PC['bothmono'], 0.10, 0.93, 'left', 'center'),
]
for lab, a, u, c, tx, ty, ha, va in pts_b:
    axp.plot(a, u, 'o', ms=5.5, color=c, zorder=6, mew=0.7, mec='k', clip_on=False)
    axp.text(tx, ty, rf'$({lab})$', fontsize=7, ha=ha, va=va, color=c, zorder=6,
             clip_on=False, fontweight='bold')

# shared Dr / Gaussian legend, to the right of Fig. 6(b)
h = [Line2D([], [], color=COLS[i], ls=LS[i], lw=1.3) for i in range(3)]
h.append(Line2D([], [], color='0.55', ls=':', lw=1.0))
labs = [r'$D_r=10^{-3}$', r'$D_r=0.1$', r'$D_r=10$', 'Gaussian']
fig.legend(h, labs, loc='center left', bbox_to_anchor=(0.765, 0.875),
           frameon=False, handlelength=2.0, fontsize=7.5, labelspacing=0.35)

# distribution grid
gs = GridSpec(2, 5, figure=fig, left=0.078, right=0.995, bottom=0.055, top=0.685,
              wspace=0.26, hspace=0.42)

columns = [
    dict(key='onlyK_weak', uz=0.0, a=0.0, w=0.3,
         title=r'only $\mathcal{K}^{\rm st}$',
         sub=r'$\omega/r=0.3$, $u_{0z}=0$, $a=0$',
         rmax=62, smax=5.0,
         vloc_top='right', vloc_bot='right'),
    dict(key='both', uz=0.0, a=0.0, w=2.5,
         title=r'both nonmonotonic',
         sub=r'$\omega/r=2.5$, $u_{0z}=0$, $a=0$',
         rmax=32, smax=5.0,
         vloc_top='right', vloc_bot='right'),
    dict(key='onlyK', uz=0.6, a=0.0, w=2.5,
         title=r'only $\mathcal{K}^{\rm st}$',
         sub=r'$\omega/r=2.5$, $u_{0z}=0.6$, $a=0$',
         rmax=48, smax=5.0,
         vloc_top='right', vloc_bot='right'),
    dict(key='onlyMSD', uz=0.0, a=0.6, w=2.5,
         title=r'only $\langle\mathbf{r}^{2}\rangle^{\rm st}$',
         sub=r'$\omega/r=2.5$, $u_{0z}=0$, $a=0.6$',
         rmax=50, smax=5.0,
         vloc_top='right', vloc_bot='left'),
    dict(key='bothmono', uz=1.0, a=0.0, w=2.5,
         title=r'both monotonic',
         sub=r'$\omega/r=2.5$, $u_{0z}=1$, $a=0$',
         rmax=62, smax=5.0,
         vloc_top='right', vloc_bot='right'),
]

log = []
for j, col in enumerate(columns):
    ax = fig.add_subplot(gs[0, j])
    bx = fig.add_subplot(gs[1, j])
    sg = np.linspace(0.01, 6, 500)
    bx.plot(sg, gauss(sg), color='0.55', ls=':', lw=0.9, zorder=0)

    r2s, Ks = [], []
    w = col.get('w', 2.5)
    for i, Dr in enumerate(DRS):
        tag = f"{col['key']}_Dr{Dr:g}"
        Ksim, r2sim = float(HG[tag+'_K']), float(HG[tag+'_r2'])
        t = th_row(col['key'], Dr)
        r2s.append(t['r2']); Ks.append(t['K'])
        log.append(f"{col['key']} Dr={Dr:g}: MSD sim {r2sim:.3f} th {t['r2']:.3f}; "
                   f"K sim {Ksim:.4f} th {t['K']:.4f}")
        m, p = HG[tag+'_r'], HG[tag+'_p']
        ax.plot(m, m**2*p, color=COLS[i], ls=LS[i], lw=1.15)
        s, ps = HG[tag+'_s'], HG[tag+'_ps']
        bx.semilogy(s, ps, color=COLS[i], ls=LS[i], lw=1.15)

    ax.set_xlim(0, col['rmax']); ax.set_ylim(bottom=0)
    ax.set_xlabel(r'$|\mathbf{r}|$', fontsize=8)
    if j == 0:
        ax.set_ylabel(r'$|\mathbf{r}|^2P(|\mathbf{r}|)$', fontsize=8)
    ax.set_title(rf'$({chr(97+j)})$  {col["title"]}'+'\n'+col['sub'],
                 fontsize=6.4, pad=3.5, linespacing=1.25)

    ha = 'right' if col['vloc_top']=='right' else 'left'
    x0 = 0.95 if ha=='right' else 0.06
    ax.text(x0, 0.96, r'$\langle\mathbf{r}^{2}\rangle^{\rm st}$', transform=ax.transAxes,
            ha=ha, va='top', fontsize=6, color='0.2')
    for i, v in enumerate(r2s):
        ax.text(x0, 0.96-0.10*(i+1), f'{v:.0f}', transform=ax.transAxes,
                ha=ha, va='top', fontsize=6.5, color=COLS[i])

    bx.set_xlim(0, col['smax']); bx.set_ylim(1e-5, 6)
    # long s-label only on the middle column, short elsewhere, to avoid collisions
    if j == 2:
        bx.set_xlabel(r'$s=|\mathbf{r}|/\langle\mathbf{r}^{2}\rangle^{1/2}$', fontsize=8)
    else:
        bx.set_xlabel(r'$s$', fontsize=8)
    if j == 0:
        bx.set_ylabel(r'$P(s)$', fontsize=8)
    ha = 'right' if col['vloc_bot']=='right' else 'left'
    x0 = 0.95 if ha=='right' else 0.07
    y0 = 0.96 if col['vloc_bot']=='right' else 0.44
    dy = 0.10 if col['vloc_bot']=='right' else 0.095
    va = 'top'
    bx.text(x0, y0, r'$\mathcal{K}^{\rm st}$', transform=bx.transAxes,
            ha=ha, va=va, fontsize=6, color='0.2')
    for i, v in enumerate(Ks):
        bx.text(x0, y0-dy*(i+1), f'{v:.2f}', transform=bx.transAxes,
                ha=ha, va=va, fontsize=6.5, color=COLS[i])
    style(ax); style(bx)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT/'fig8.pdf')
fig.savefig(OUT/'fig8.png', dpi=320)
print('\n'.join(log))
