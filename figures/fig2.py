"""Fig. 2 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting'.
(a) steady-state MSD <r^2>^st vs D_r under complete resetting for u0z = 0, 0.5, 1; (b) <r^2>^st vs u0z for
D_r = 0.01, 0.5, 2 (theory lines, Langevin symbols); (c)-(e) steady position density rho(x,z) at D_r = 0.01, 0.33, 10
(u0z = 0) with the 50% and 90% highest-density contours.
Data: data/fig2/msd_pooled/fig2{a,b}_*.dat (analysis/collect_msd.py) and data/fig2/density_Dr=*.npz
(2D histograms of Langevin steady-state positions, simulation/density_samples.py + analysis/fig2_density_histograms.py).
Usage (repo root): python figures/fig2.py   ->  figures/output/fig2.{pdf,png}
"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'fig2'
POOL = DATA / 'msd_pooled'     # Langevin MSD pooled by analysis/collect_msd.py
OUT = HERE / 'output'
INK = '#161616'
FS = 7.5
ALIGN = {0.0: '#00897B', 0.5: '#6A3D9A', 1.0: '#C2185B'}          # same as Fig. 1(b): teal, purple, magenta
DRCOL = {0.01: '#0B1F4B', 0.5: '#6F7F9E', 2.0: '#B79A2B'}          # (b): navy, slate, sand (sequential, not the u0z palette)
LS = ['-', '--', ':']; MK = ['o', 's', '^']
W = 5.94
WINDOW = 25.0                  # half-width of panels (c)-(e); the shipped histograms use this window
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 8.5,
                     'xtick.labelsize': FS, 'ytick.labelsize': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
R_, OM, D_, V0 = 1.0, 2.5, 1.0, 10.0


def msd(Dr, uz):
    Dr = np.asarray(Dr, float); lam = R_ + 2 * Dr
    return 6 * D_ / R_ + 2 * V0**2 / (R_ * (OM**2 + lam**2)) * (lam + OM**2 * (2 * Dr + R_ * uz**2) / (lam * (R_ + 6 * Dr)))


def style(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6, labelsize=FS, pad=2)
    ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6, width=0.45)


def letter(ax, s):
    ax.text(0.04, 0.965, rf'$\mathrm{{({s})}}$', transform=ax.transAxes, ha='left', va='top', fontsize=9.5, color=INK, zorder=10)


def sim_symbols(ax, x, y, err, col, mk, ms=3.6, mew=0.8):
    ax.plot(x, y, ls='none', marker=mk, ms=ms, mfc='white', mec=col, mew=mew, zorder=3)
    ax.figure.canvas.draw(); tr = ax.transData
    lo = tr.transform(np.column_stack([x, y - err]))[:, 1]; hi = tr.transform(np.column_stack([x, y + err]))[:, 1]
    big = 0.5 * (hi - lo) > 0.5 * ms * ax.figure.dpi / 72.
    if big.any(): ax.errorbar(x[big], y[big], yerr=err[big], fmt='none', ecolor=col, elinewidth=0.6, capsize=1.2, zorder=2)
    return int(big.sum())


def plain(y, p): return f'{y:g}'


# ---------------------------------------------------------------- layout (inches -> figure fractions)
H = 4.83
def rect(l, b, w, h): return [l / W, b / H, w / W, h / H]
fig = plt.figure(figsize=(W, H))
top_b, top_h, wtop = 2.28, 2.5, 2.30
axa = fig.add_axes(rect(0.60, top_b, wtop, top_h)); axb = fig.add_axes(rect(0.60 + wtop + 0.64, top_b, wtop, top_h))
sq = 1.40; gap = 0.12; bot_b = 0.42; left0 = 0.60
axd = [fig.add_axes(rect(left0 + i * (sq + gap), bot_b, sq, sq)) for i in range(3)]
cax = fig.add_axes(rect(left0 + 3 * sq + 2 * gap + 0.10, bot_b, 0.10, sq))

# ---------------------------------------------------------------- (a)
xx = np.geomspace(0.01, 100, 1500)
for (uz, c), l, m in zip(ALIGN.items(), LS, MK):
    axa.plot(xx, msd(xx, uz), color=c, ls=l, lw=1.3, zorder=2)
axa.set_xscale('log'); axa.set_yscale('log'); style(axa)
axa.set_xlim(0.0085, 118); axa.set_ylim(5.2, 330)
axa.set_xlabel(r'$D_r$', labelpad=1.5); axa.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$', labelpad=2)
axa.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100])); axa.xaxis.set_major_formatter(FuncFormatter(plain))
axa.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); axa.xaxis.set_minor_formatter(NullFormatter())
axa.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200])); axa.yaxis.set_major_formatter(FuncFormatter(plain))
axa.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); axa.yaxis.set_minor_formatter(NullFormatter())
stats = {}
for (uz, c), m in zip(ALIGN.items(), MK):
    d = np.loadtxt(POOL / f'fig2a_uz0={uz:g}.dat'); x, y, e, th = d[:, :4].T
    assert np.allclose(th, msd(x, uz), rtol=1e-7)   # theory column of the pooled file is evaluated at the (4-digit) tabulated D_r
    nb = sim_symbols(axa, x, y, e, c, m); stats[('a', uz)] = (len(x), np.max(abs(y / th - 1)), np.max(e / th), nb)
# large-D_r limit
axa.axhline(6.0, color='#6d6d6d', lw=0.7, ls=(0, (1.2, 2.0)), zorder=1)
axa.text(0.0112, 6.35, r'$6D/r$', color='#555555', fontsize=FS, ha='left', va='bottom')
# diamonds (c)-(e) on the u0z = 0 curve
dmd = {'c': 0.01, 'd': 0.33, 'e': 10.0}
for k, dr in dmd.items():
    axa.plot([dr], [msd(dr, 0.0)], marker='D', ms=4.6, mfc=INK, mec='white', mew=0.6, ls='none', zorder=6)
axa.annotate(r'$\mathrm{(c)}$', (0.01, msd(0.01, 0.0)), xytext=(3, -8), textcoords='offset points', ha='left', va='top', fontsize=FS, zorder=7)
axa.annotate(r'$\mathrm{(e)}$', (10, msd(10, 0.0)), xytext=(-5, -5), textcoords='offset points', ha='right', va='top', fontsize=FS, zorder=7)
axa.annotate(r'$\mathrm{(d)}$ maximum', (0.331, msd(0.331, 0.0)), xytext=(0.331, 30.5), textcoords='data', ha='center', va='center',
             fontsize=FS, color=INK, zorder=7, arrowprops=dict(arrowstyle='-|>', lw=0.6, color='#444444', shrinkA=1, shrinkB=4, mutation_scale=6))
letter(axa, 'a')
h = [Line2D([], [], color=c, ls=l, lw=1.3, marker=m, ms=3.6, mfc='white', mew=0.8) for (uz, c), l, m in zip(ALIGN.items(), LS, MK)]
axa.legend(h, [rf'$u_{{0z}}={v:g}$' for v in ALIGN], loc='upper right',
           frameon=False, fontsize=FS + 0.5, handlelength=2.3, labelspacing=0.4, borderaxespad=0.3)

# ---------------------------------------------------------------- (b)
xb = np.linspace(0, 1, 1001)
for (dr, c), l in zip(DRCOL.items(), LS):
    axb.plot(xb, msd(dr, xb), color=c, ls=l, lw=1.3, zorder=2)
axb.set_yscale('log'); style(axb); axb.set_xlim(-0.025, 1.025); axb.set_ylim(30, 290)
axb.set_xlabel(r'$u_{0z}$', labelpad=1.5); axb.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$', labelpad=2)
axb.set_xticks([0, .25, .5, .75, 1]); axb.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:g}'))
axb.yaxis.set_major_locator(FixedLocator([40, 60, 100, 200])); axb.yaxis.set_major_formatter(FuncFormatter(plain))
axb.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); axb.yaxis.set_minor_formatter(NullFormatter())
for (dr, c), m in zip(DRCOL.items(), MK):
    d = np.loadtxt(POOL / f'fig2b_Dr={dr:g}.dat'); x, y, e, th = d[:, :4].T
    assert np.allclose(th, msd(dr, x), rtol=1e-7)
    nb = sim_symbols(axb, x, y, e, c, m); stats[('b', dr)] = (len(x), np.max(abs(y / th - 1)), np.max(e / th), nb)
letter(axb, 'b')
h = [Line2D([], [], color=c, ls=l, lw=1.3, marker=m, ms=3.6, mfc='white', mew=0.8) for (dr, c), l, m in zip(DRCOL.items(), LS, MK)]
axb.legend(h, [rf'$D_r={v:g}$' for v in DRCOL], loc='upper left', bbox_to_anchor=(0.0, 0.89), frameon=False, fontsize=FS + 0.5,
           handlelength=2.3, labelspacing=0.4, borderaxespad=0.3)

# ---------------------------------------------------------------- (c)-(e)
NB = int(round(2 * WINDOW / 0.5))
edges = np.linspace(-WINDOW, WINDOW, NB + 1); cen = 0.5 * (edges[1:] + edges[:-1]); dA = (edges[1] - edges[0])**2
cmap = plt.get_cmap('magma_r').copy(); cmap.set_bad('white'); norm = LogNorm(1e-5, 1e-1)
CY = '#35E0F0'
info = {}
for ax, (k, dr) in zip(axd, dmd.items()):
    Z = np.load(DATA / f'density_Dr={dr:g}.npz'); N = int(Z['N'])   # analysis/fig2_density_histograms.py
    assert np.allclose(Z['edges'], edges)
    H2 = Z['H2'].astype(float); rho = H2 / (N * dA)      # rho(x,z) = int dy P
    show = np.ma.masked_where(rho < 1e-5, rho)
    ax.pcolormesh(edges, edges, show.T, cmap=cmap, norm=norm, rasterized=True, linewidth=0, zorder=1)
    # contours: smallest regions holding 50 % / 90 % of the probability (of ALL samples; histogram over a wide range)
    Hw = Z['Hw'].astype(float); ex = Z['wide_edges']; Hs = gaussian_filter(Hw, 1.2) / N
    srt = np.sort(Hs.ravel())[::-1]; cs = np.cumsum(srt)
    lev = {p: srt[np.searchsorted(cs, p)] for p in (0.5, 0.9)}
    cx = 0.5 * (ex[1:] + ex[:-1])
    ax.contour(cx, cx, Hs.T, levels=[lev[0.9]], colors=[CY], linewidths=0.9, linestyles=[(0, (3.2, 1.8))], zorder=3)
    ax.contour(cx, cx, Hs.T, levels=[lev[0.5]], colors=['white'], linewidths=0.9, linestyles=['-'], zorder=3)
    ax.plot([0], [0], marker='o', ms=2.6, mfc='black', mec='white', mew=0.5, ls='none', zorder=5)
    ax.set_xlim(-WINDOW, WINDOW); ax.set_ylim(-WINDOW, WINDOW); ax.set_aspect('equal')
    style(ax); ax.set_xticks([-20, -10, 0, 10, 20]); ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel(r'$x$', labelpad=1.5)
    if k == 'c': ax.set_ylabel(r'$z$', labelpad=1, rotation=0, va='center')
    else: ax.tick_params(labelleft=False)
    letter(ax, k)
    th = float(msd(dr, 0.0))
    ax.text(0.04, 0.80, rf'$D_r={dr:g}$' + '\n' + rf'$\langle\mathbf{{r}}^{{2}}\rangle_r^{{\mathrm{{st}}}}={th:.1f}$', transform=ax.transAxes, ha='left', va='top',
            fontsize=FS, linespacing=1.35, color=INK, zorder=10, bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.78))
    info[k] = dict(Dr=dr, N=N, msd_sample=float(Z['msd_sample']), msd_th=th, lev50=lev[0.5], lev90=lev[0.9])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, cax=cax); cb.set_label(r'$\rho(x,z)$', labelpad=1.5, fontsize=8.5)
cb.ax.tick_params(direction='in', labelsize=FS, length=2.5, width=0.6, pad=2); cb.ax.tick_params(which='minor', length=1.3, width=0.4, direction='in')
cb.outline.set_linewidth(0.6)

# orientation key + contour legend, inside (c) (white region far from the distribution)
axc = axd[0]
def key_arrow(p0, p1, **kw):
    axc.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=6, lw=0.85, color=INK, shrinkA=0, shrinkB=0, zorder=6, **kw))
u = WINDOW / 25.
x0, z0 = -21.0 * u, -21.0 * u
key_arrow((x0, z0), (x0, z0 + 10.5 * u)); key_arrow((x0, z0), (x0 + 10.5 * u, z0))
axc.text(x0 - 1.0 * u, z0 + 10.5 * u + 0.8 * u, r'$\omega\widehat{\mathbf{z}}$', fontsize=FS, ha='left', va='bottom', color=INK, zorder=6)
axc.text(x0 + 11.2 * u, z0 - 0.2 * u, r'$\widehat{\mathbf{u}}_{0}$', fontsize=FS, ha='left', va='center', color=INK, zorder=6)
leg_h = [Line2D([], [], color='white', lw=1.0), Line2D([], [], color=CY, lw=1.0, ls=(0, (3.2, 1.8)))]
lg = axc.legend(leg_h, ['50%', '90%'], loc='lower right', fontsize=FS, frameon=True, framealpha=1, facecolor='#262626', edgecolor='#262626',
                labelcolor='white', handlelength=1.6, handletextpad=0.5, labelspacing=0.25, borderpad=0.3, borderaxespad=0.25)
lg.set_zorder(8)
OUT.mkdir(exist_ok=True); fig.savefig(OUT / 'fig2.pdf', dpi=600)
fig.savefig(OUT / 'fig2.png', dpi=200)
for k, v in stats.items(): print(k, f'n={v[0]} max|dev|={v[1]:.3%} max relSE={v[2]:.3%} bars={v[3]}')
for k, v in info.items(): print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()})
