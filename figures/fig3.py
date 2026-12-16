"""Fig. 3 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting'.
(a) <r^2>^st vs a at D_r=0.5 for u0z=0, 0.5, 1; (b) <r^2>^st vs D_r at u0z=0 for a=0, 0.3, 0.6, 0.9;
(c) the boundary a*(u0z) for omega/r=1, 2.5, 10 (D=0, analytic, figures/astar_common.py);
(d) normalised MSD vs D_r at D=0 for three (u0z, a); (e) position-only resetting (r,u)->(a r,u), a=0, 0.5, 0.9.
Theory lines, Langevin symbols. r=1, omega=2.5, D=1, v0=10 unless stated.
Data: data/fig3/partial/full_vs_*.dat (slurm/partial), data/fig3/astar/full_vs_*.dat (slurm/astar), both pooled by
analysis/collect_partial.py; data/fig3/position_only_reset.json (simulation/position_only_reset_sim.py).
Usage (repo root): python figures/fig3.py   ->  figures/output/fig3.{pdf,png}
       VARIANT=A python figures/fig3.py  ->  four-panel version without (e), figures/output/fig3_four_panel.*
"""
import os, sys, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator, MultipleLocator
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import astar_common as P3
VARIANT = os.environ.get('VARIANT', 'B')      # B = five panels (manuscript); A = four panels, without (e)
DATA = HERE.parent / 'data' / 'fig3'
NOOR = DATA / 'position_only_reset.json'
OUT = HERE / 'output'
INK = '#161616'; FS = 7.5; W = 5.94
ALIGN = {0.0: '#00897B', 0.5: '#6A3D9A', 1.0: '#C2185B'}
ACM = LinearSegmentedColormap.from_list('a', ['#00897B', '#2F6DB0', '#1A1F5C'])
def acol(a): return ACM(a / 0.9)
LS = ['-', '--', ':', '-.']; MK = ['o', 's', '^', 'D']
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 8.5,
                     'xtick.labelsize': FS, 'ytick.labelsize': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
R_, OM, D_, V0 = 1.0, 2.5, 1.0, 10.0

def msd0(Dr, uz, D=D_):
    Dr = np.asarray(Dr, float); lam = R_ + 2 * Dr
    return 6 * D / R_ + 2 * V0**2 / (R_ * (OM**2 + lam**2)) * (lam + OM**2 * (2 * Dr + R_ * uz**2) / (lam * (R_ + 6 * Dr)))
def meansq0(Dr, uz):
    lam = R_ + 2 * np.asarray(Dr, float); return V0**2 * (uz**2 / lam**2 + (1 - uz**2) / (lam**2 + OM**2))
def msd_partial(Dr, uz, a, D=D_):
    a = np.asarray(a, float); return msd0(Dr, uz, D) / (1 - a**2) + 2 * a / (1 + a) * meansq0(Dr, uz) / (1 - a)**2
def msd_noorient(Dr, a):
    g = 2 * np.asarray(Dr, float) + R_ * (1 - a)
    return (6 * D_ + 2 * V0**2 / 3 * (1 / g + 2 * g / (g**2 + OM**2))) / (R_ * (1 - a**2))
# self-checks: a=0 reduces to Eq. MSD_st; position-only at a=0 = MSD_st at u0z^2=1/3; D=0 scaling form
_d = np.geomspace(.01, 100, 50)
assert np.allclose(msd_partial(_d, .3, 0.), msd0(_d, .3))
assert np.allclose(msd_noorient(_d, 0.), msd0(_d, np.sqrt(1 / 3)))
assert np.allclose(msd_partial(_d, .3, .5, D=0) * (1 - .25) / 200, P3.G(_d, 2.5, .3, .5))

def style(ax):
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6, labelsize=FS, pad=2)
    ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6, width=0.45)
def letter(ax, s, x=0.04, y=0.965):
    ax.text(x, y, rf'$\mathrm{{({s})}}$', transform=ax.transAxes, ha='left', va='top', fontsize=9.5, color=INK, zorder=10)
def plain(y, p): return f'{y:g}'
def logx(ax):
    ax.set_xscale('log'); ax.set_xlim(0.0085, 118)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100])); ax.xaxis.set_major_formatter(FuncFormatter(plain))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); ax.xaxis.set_minor_formatter(NullFormatter())
def logy(ax, ticks):
    ax.set_yscale('log'); ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FuncFormatter(plain))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100)); ax.yaxis.set_minor_formatter(NullFormatter())
def sim_symbols(ax, x, y, err, col, mk, ms=3.6, mew=0.8, mfc='white'):
    ax.plot(x, y, ls='none', marker=mk, ms=ms, mfc=mfc, mec=col, mew=mew, zorder=3)
    ax.figure.canvas.draw(); tr = ax.transData
    lo = tr.transform(np.column_stack([x, y - err]))[:, 1]; hi = tr.transform(np.column_stack([x, y + err]))[:, 1]
    big = 0.5 * (hi - lo) > 0.5 * ms * ax.figure.dpi / 72.
    if big.any(): ax.errorbar(x[big], y[big], yerr=err[big], fmt='none', ecolor=col, elinewidth=0.6, capsize=1.2, zorder=2)
    return int(big.sum())
def load(p):
    d = np.loadtxt(p); assert d.ndim == 2 and d.shape[1] == 11 and np.isfinite(d).all(); return d
def H(c, l, m, ms=3.6): return Line2D([], [], color=c, ls=l, lw=1.3, marker=m, ms=ms, mfc='white', mew=0.8)

# ---------------------------------------------------------------- layout
if VARIANT == 'A':
    Hf = 4.75
    def rect(l, b, w, h): return [l / W, b / Hf, w / W, h / Hf]
    fig = plt.figure(figsize=(W, Hf))
    wp, hp = 2.30, 1.86
    axa = fig.add_axes(rect(0.60, 2.70, wp, hp)); axb = fig.add_axes(rect(0.60 + wp + 0.64, 2.70, wp, hp))
    axc = fig.add_axes(rect(0.60, 0.38, wp, hp)); axd = fig.add_axes(rect(0.60 + wp + 0.64, 0.38, wp, hp)); axe = None
else:
    Hf = 4.75
    def rect(l, b, w, h): return [l / W, b / Hf, w / W, h / Hf]
    fig = plt.figure(figsize=(W, Hf))
    wp, hp = 2.30, 1.86
    axa = fig.add_axes(rect(0.60, 2.70, wp, hp)); axb = fig.add_axes(rect(0.60 + wp + 0.64, 2.70, wp, hp))
    ws, gs = 1.42, 0.535
    axc = fig.add_axes(rect(0.50, 0.38, ws, hp)); axd = fig.add_axes(rect(0.50 + ws + gs, 0.38, ws, hp))
    axe = fig.add_axes(rect(0.50 + 2 * (ws + gs), 0.38, ws, hp))
stats = {}

# ---------------------------------------------------------------- (a)
ax = axa; aa = np.linspace(0, 0.95, 1001)
for (uz, c), l in zip(ALIGN.items(), LS):
    ax.plot(aa, msd_partial(0.5, uz, aa), color=c, ls=l, lw=1.3, zorder=2)
style(ax); logy(ax, [100, 1000, 10000]); ax.set_xlim(-0.02, 0.97); ax.set_ylim(40, 3e4)
ax.set_xticks([0, .2, .4, .6, .8]); ax.xaxis.set_major_formatter(FuncFormatter(plain))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: {100: r'$10^2$', 1000: r'$10^3$', 10000: r'$10^4$'}[v]))
ax.set_xlabel(r'$a$', labelpad=1.5); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}$', labelpad=2)
for (uz, c), m in zip(ALIGN.items(), MK):
    d = load(DATA / 'partial' / f'full_vs_a_Dr=0.5_uz0={uz:.1f}.dat'); x, y, e = d[:, :3].T
    th = msd_partial(0.5, uz, x); assert np.allclose(th, d[:, 8], rtol=1e-5)
    sim_symbols(ax, x, y, e, c, m); stats[('a', uz)] = (x, y, e, th, d[:, 5])
ax.legend([H(c, l, m) for (u, c), l, m in zip(ALIGN.items(), LS, MK)], [rf'$u_{{0z}}={u:g}$' for u in ALIGN],
          loc='upper left', bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=FS + 0.5, handlelength=2.3, labelspacing=0.4,
          borderaxespad=0.3)
ax.text(0.5, 0.94, r'$D_r=0.5$', transform=ax.transAxes, fontsize=FS + 0.5, ha='center', va='top')
letter(ax, 'a')

# ---------------------------------------------------------------- (b)
ax = axb; xx = np.geomspace(0.0085, 118, 1500); AB = [0, .3, .6, .9]
for a, l in zip(AB, LS):
    ax.plot(xx, msd_partial(xx, 0., a), color=acol(a), ls=l, lw=1.3, zorder=2)
style(ax); logx(ax); logy(ax, [10, 100, 1000]); ax.set_ylim(4, 1e4)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: {10: '10', 100: r'$10^2$', 1000: r'$10^3$'}[v]))
ax.set_xlabel(r'$D_r$', labelpad=1.5); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}$', labelpad=2)
for a, m in zip(AB, MK):
    d = load(DATA / 'partial' / f'full_vs_Dr_partial_a={a:g}_uz0=0.0.dat'); x, y, e = d[:, :3].T
    th = msd_partial(x, 0., a); assert np.allclose(th, d[:, 8], rtol=1e-5)
    sim_symbols(ax, x, y, e, acol(a), m, ms=3.6 if m != 'D' else 3.1); stats[('b', a)] = (x, y, e, th, d[:, 5])
ax.legend([H(acol(a), l, m, 3.6 if m != 'D' else 3.1) for a, l, m in zip(AB, LS, MK)], [rf'$a={a:g}$' for a in AB],
          loc='lower left', ncol=2, columnspacing=1.0, frameon=False, fontsize=FS + 0.5, handlelength=2.3, labelspacing=0.35,
          borderaxespad=0.3)
ax.text(0.96, 0.94, r'$u_{0z}=0$', transform=ax.transAxes, fontsize=FS + 0.5, ha='right', va='top')
letter(ax, 'b')

# ---------------------------------------------------------------- (c)
ax = axc; uu = np.linspace(0, 1, 401); als = [1.0, 2.5, 10.0]
curves = {al: np.array([P3.astar(al, u) for u in uu]) for al in als}
P3.checks(uu, curves, verbose=False)
lsa = {1.0: '--', 2.5: '-', 10.0: ':'}; lwa = {1.0: 1.2, 2.5: 1.4, 10.0: 1.4}
ax.fill_between(np.r_[-0.03, uu], 0, np.r_[curves[2.5][0], curves[2.5]], color='#9aa3b5', alpha=0.25, lw=0, zorder=0)
for al in als: ax.plot(uu, curves[al], color=INK, ls=lsa[al], lw=lwa[al], zorder=2)
CASES = [(0.3, 0.5, INK, 'o', '-'), (0.3, 0.9, '#B79A2B', 's', '--'), (0.0, 0.9, acol(0.9), '^', '-.')]
for uz, a, c, m, _ in CASES:
    below = a < P3.astar(2.5, uz)
    ax.plot(uz, a, ls='none', marker=m, ms=5, mec=c, mfc=c if below else 'white', mew=1.0, zorder=4, clip_on=False)
style(ax); ax.set_xlim(-0.03, 1.0); ax.set_ylim(0, 1.12)
ax.xaxis.set_major_locator(MultipleLocator(0.2 if VARIANT == 'A' else 0.5)); ax.xaxis.set_minor_locator(MultipleLocator(0.05 if VARIANT == 'A' else 0.1))
ax.yaxis.set_major_locator(FixedLocator([0, .2, .4, .6, .8, 1.])); ax.yaxis.set_minor_locator(MultipleLocator(0.05 if VARIANT == 'A' else 0.1))
ax.xaxis.set_major_formatter(FuncFormatter(plain)); ax.yaxis.set_major_formatter(FuncFormatter(plain))
ax.set_xlabel(r'$u_{0z}$', labelpad=1.5); ax.set_ylabel(r'$a^{\star}$', labelpad=2)
xa = 0.20 if VARIANT == 'A' else 0.19
if VARIANT == 'A':
    tnm = ax.text(xa, 0.30, 'nonmonotonic', fontsize=FS, color='0.15', ha='center', va='center', style='italic')
else:   # single line, rotated, in the shaded band between the omega/r=1 and omega/r=2.5 curves
    tnm = ax.text(0.10, 0.71, 'nonmonotonic', fontsize=6.5,
                  color='0.15', ha='center', va='center', style='italic', rotation=90)
NM_CHECK = (ax, tnm, uu, curves)
ax.text(0.73 if VARIANT == 'A' else 0.77, 0.30 if VARIANT == 'A' else 0.25, 'monotonic', fontsize=FS, color='0.35', ha='center', va='center', style='italic')
ax.legend([Line2D([], [], color=INK, ls=lsa[al], lw=lwa[al]) for al in als], [rf'$\omega/r={al:g}$' for al in als],
          loc='upper right', frameon=False, fontsize=FS + 0.5 if VARIANT == 'A' else FS, handlelength=2.0 if VARIANT == 'A' else 1.7,
          labelspacing=0.3, borderaxespad=0.3)
letter(ax, 'c')

# ---------------------------------------------------------------- (d)
ax = axd; G = P3.G
for uz, a, c, m, l in CASES:
    ax.plot(xx, G(xx, 2.5, uz, a) / G(0.0, 2.5, uz, a), color=c, ls=l, lw=1.3, zorder=2)
ax.axhline(1.0, color='#6d6d6d', lw=0.6, ls=(0, (1.2, 2.0)), zorder=1)
style(ax); logx(ax); ax.set_ylim(0, 1.24)
if VARIANT == 'B': ax.xaxis.set_major_locator(FixedLocator([0.01, 1, 100]))
ax.yaxis.set_major_locator(FixedLocator([0, .2, .4, .6, .8, 1.])); ax.yaxis.set_minor_locator(MultipleLocator(0.1))
ax.yaxis.set_major_formatter(FuncFormatter(plain))
ax.set_xlabel(r'$D_r$', labelpad=1.5)
ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}(D_r)\,/\,\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}(0)$', labelpad=2)
for uz, a, c, m, l in CASES:
    d = load(DATA / 'astar' / f'full_vs_Dr_partial_a={a:g}_uz0={uz:.1f}.dat'); x, y, e = d[:, :3].T
    th = msd_partial(x, uz, a, D=0.); assert np.allclose(th, d[:, 8], rtol=1e-5)
    nrm = 2 * V0**2 / (1 - a**2) * G(0.0, 2.5, uz, a)
    sim_symbols(ax, x, y / nrm, e / nrm, c, m); stats[('d', (uz, a))] = (x, y, e, th, None)
ax.legend([H(c, l, m) for _, _, c, m, l in CASES], [rf'$({uz:g},\,{a:g})$' for uz, a, *_ in CASES],
          title=r'$(u_{0z},a)$', title_fontsize=FS, loc='lower left', frameon=False, fontsize=FS + (0.5 if VARIANT == 'A' else 0),
          handlelength=2.0 if VARIANT == 'A' else 1.7, labelspacing=0.3, borderaxespad=0.3)._legend_box.align = 'left'
letter(ax, 'd')

# ---------------------------------------------------------------- (e) position-only resetting
if axe is not None:
    ax = axe; J = json.load(open(NOOR)); AE = [0.0, 0.5, 0.9]
    for a, l, m in zip(AE, LS, MK):
        ax.plot(xx, msd_noorient(xx, a), color=acol(a), ls='-', lw=1.3, zorder=2)
        ax.plot(xx, msd_partial(xx, 0., a), color=acol(a), ls=(0, (2.2, 1.6)), lw=0.9, alpha=0.85, zorder=1)
        Rr = [q for q in J['results'] if q['a'] == a]; x = np.array([q['Dr'] for q in Rr]); y = np.array([q['sim'] for q in Rr])
        e = np.array([q['err'] for q in Rr]); th = msd_noorient(x, a); assert np.allclose(th, [q['theory'] for q in Rr], rtol=1e-8)
        sim_symbols(ax, x, y, e, acol(a), m); stats[('e', a)] = (x, y, e, th, None)
    style(ax); logx(ax); ax.xaxis.set_major_locator(FixedLocator([0.01, 1, 100])); logy(ax, [10, 100, 1000]); ax.set_ylim(4, 1e4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: {10: '10', 100: r'$10^2$', 1000: r'$10^3$'}[v]))
    ax.set_xlabel(r'$D_r$', labelpad=1.5); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_{r,a}^{\mathrm{st}}$', labelpad=1)
    h = [H(acol(a), '-', m) for a, m in zip(AE, MK)] + [Line2D([], [], color='0.4', ls=(0, (2.2, 1.6)), lw=0.8)]
    ax.legend(h, [rf'$a={a:g}$' for a in AE] + [r'$\widehat{\mathbf{u}}\to\widehat{\mathbf{u}}_0$'], loc='lower left', frameon=False,
              fontsize=FS, handlelength=1.7, labelspacing=0.3, borderaxespad=0.3)
    ax.text(0.96, 0.965, r'$\widehat{\mathbf{u}}\to\widehat{\mathbf{u}}$', transform=ax.transAxes, fontsize=FS + 0.5, ha='right', va='top')
    letter(ax, 'e')

ax_, t_, uu_, cv_ = NM_CHECK; _dpi = fig.dpi; fig.set_dpi(600); fig.canvas.draw()
bb = t_.get_window_extent(fig.canvas.get_renderer()).transformed(ax_.transData.inverted())
if VARIANT == 'B':
    us = np.linspace(bb.x0, bb.x1, 50)
    lo = np.interp(us, uu_, cv_[1.0]); hi = np.interp(us, uu_, cv_[2.5])
    marg_lo = bb.y0 - lo.max(); marg_hi = hi.min() - bb.y1
    # markers: triangle at (0,0.9), circle at (0.3,0.5), square at (0.3,0.9); marker half-size ~2.5pt
    print(f'nonmonotonic label bbox u {bb.x0:.3f}..{bb.x1:.3f}, a {bb.y0:.3f}..{bb.y1:.3f}; gap to omega/r=1 curve {marg_lo:+.3f}, to omega/r=2.5 curve {marg_hi:+.3f}')
    assert marg_lo > 0.01 and marg_hi > 0.01 and bb.x0 > 0.045 and bb.x1 < 0.27, 'label does not fit'
fig.set_dpi(_dpi)
name = 'fig3' if VARIANT == 'B' else 'fig3_four_panel'
OUT.mkdir(exist_ok=True); fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=300)
# ---------------------------------------------------------------- agreement
print(f'== VARIANT {VARIANT}')
for grp in 'abde':
    rows = [(k, v) for k, v in stats.items() if k[0] == grp]
    if not rows: continue
    dev = np.concatenate([abs(v[1] / v[3] - 1) for _, v in rows]); z = np.concatenate([(v[1] - v[3]) / v[2] for _, v in rows])
    re = np.concatenate([v[2] / v[3] for _, v in rows])
    print(f'({grp}) n={len(dev)} max|dev|={dev.max():.3%} mean dev={np.mean(np.concatenate([v[1]/v[3]-1 for _,v in rows])):+.3%} '
          f'max relerr={re.max():.3%} chi2/n={np.mean(z**2):.2f} max|z|={abs(z).max():.2f}')
    for k, v in rows: print('   ', k[1], f'max|dev| {np.max(abs(v[1]/v[3]-1)):.3%}')
for g in 'ab':
    for k, v in stats.items():
        if k[0] == g and v[4] is not None and g == 'a':
            print('(a) var(1-a^2) spread', k[1], f'{v[4].max()/v[4].min()-1:.3%}')
print('a*(0,2.5)=%.4f a*(0.3,2.5)=%.4f' % (P3.astar(2.5, 0), P3.astar(2.5, 0.3)))
for uz, a, *_ in CASES:
    y = G(xx, 2.5, uz, a) / G(0, 2.5, uz, a); i = np.argmax(y); print(f'(d) ({uz},{a}) max {y[i]-1:+.2%} at Dr={xx[i]:.3f}')
