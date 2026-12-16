"""Fig. 7 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting' (appendix): exact theory only.
Active steady MSD at D=0, v0=10 from Eq. (MSD_st), sliced through one reference point
(r, omega, D_r) = (1, 10, 0.1), with its deterministic limit D_r=0, Eq. (msd_det), overlaid as thin lines.
  (a) vs omega   at r=1,  D_r=0.1  [thin: D_r=0]
  (b) vs r       at omega=10, D_r=0.1  [thin: D_r=0]
  (c) vs D_r     at r=1,  omega=10   [left-axis marks: D_r->0 values, Eq. (msd_det)]
Exact asymptotes (gray dashed): (a) 2v0^2/omega^2 [D_r=0, u0z=0]; right-axis marks: omega->inf, Eq. (msd_fastw);
(b) A/r, Eq. (msd_weakr), and 2v0^2/r^2, Eq. (msd_fastr); (c) v0^2/(r D_r).
Usage (repo root): python figures/fig7.py   ->  figures/output/fig7.{pdf,png}"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

V0 = 10.0; R0, W0, DR0 = 1.0, 10.0, 0.1
UZ = (0.0, 0.5, 1.0)
C = ['#0072B2', '#009E73', '#D55E00']; LS = ['-', '--', ':']

def msd(Dr, r, w, uz, D=0.0, v0=V0):                     # Eq. (MSD_st)
    lam = r + 2 * Dr
    return 6 * D / r + 2 * v0**2 / (r * (w**2 + lam**2)) * (lam + w**2 * (2 * Dr + r * uz**2) / (lam * (r + 6 * Dr)))
def msd_det(r, w, uz, v0=V0):                            # Eq. (msd_det)
    return 2 * v0**2 * (r**2 + w**2 * uz**2) / (r**2 * (r**2 + w**2))
def msd_fastw(Dr, r, uz, v0=V0):                         # Eq. (msd_fastw), D=0
    return 2 * v0**2 * (2 * Dr + r * uz**2) / (r * (r + 2 * Dr) * (r + 6 * Dr))
def A_weakr(Dr, w, v0=V0):                               # Eq. (msd_weakr)
    return 2 * v0**2 * (12 * Dr**2 + w**2) / (6 * Dr * (w**2 + 4 * Dr**2))

def checks():
    rng = np.random.default_rng(0); mx = 0.0
    for _ in range(5000):
        r, w, u = 10**rng.uniform(-3, 3), 10**rng.uniform(-3, 3), rng.uniform(0, 1)
        mx = max(mx, abs(msd(0.0, r, w, u) / msd_det(r, w, u) - 1))
    assert mx < 1e-12
    for u in UZ:
        e1, e2 = (abs(msd(x, 1, 10, u) / msd_det(1, 10, u) - 1) for x in (1e-6, 1e-7))
        assert e1 < 1e-3 and 9 < e1 / e2 < 11   # O(D_r) convergence
        assert abs(msd(DR0, 1, 1e5, u) / msd_fastw(DR0, 1, u) - 1) < 1e-6
        assert abs(1e-6 * msd(DR0, 1e-6, W0, u) / A_weakr(DR0, W0) - 1) < 1e-4
        assert abs(msd(DR0, 1e5, W0, u) * 1e10 / (2 * V0**2) - 1) < 1e-4
        assert abs(msd(1e6, 1, W0, u) * 1e6 / V0**2 - 1) < 1e-4
    print(f'checks passed: MSD_st(D=D_r=0) = msd_det to {mx:.1e}; limits msd_fastw, msd_weakr, msd_fastr, v0^2/(r D_r) verified')

def style(ax):
    ax.set_xscale('log'); ax.set_yscale('log')
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(LogLocator(10, numticks=12))
        a.set_minor_locator(LogLocator(10, subs=np.arange(2, 10) * .1, numticks=100))
        a.set_minor_formatter(NullFormatter())
    ax.tick_params(which='both', direction='in', top=True, right=True, width=0.6)
    ax.tick_params(which='major', length=3); ax.tick_params(which='minor', length=1.6)

def sparse(axis, decades):
    axis.set_major_locator(matplotlib.ticker.FixedLocator(decades))
    axis.set_minor_locator(LogLocator(10, subs=np.arange(1, 10) * .1, numticks=100))

def label(ax, k):
    ax.text(0.02, 0.98, f'({chr(97+k)})', transform=ax.transAxes, ha='left', va='top', fontsize=9)

def _unused_side_marks(ax, vals, side='right'):
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    x = (1.0, 1.045) if side == 'right' else (-0.045, 0.0)
    for v, c in zip(vals, C):
        ax.plot(x, [v, v], transform=tr, color=c, lw=1.1, clip_on=False, solid_capstyle='butt')

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1]/'figures'/'output')
    out = p.parse_args().out; out.mkdir(parents=True, exist_ok=True)
    checks()
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
        'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
    fig, axs = plt.subplots(1, 3, figsize=(7.05, 2.45))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.17, top=0.97, wspace=0.34)
    G = dict(color='0.45', ls=(0, (4, 2)), lw=0.7, zorder=1)
    REF = dict(color='0.7', ls=':', lw=0.6, zorder=0)

    # (a) vs omega
    ax = axs[0]; w = np.logspace(-2, 3, 400)
    for u, c, ls in zip(UZ, C, LS):
        ax.plot(w, msd(DR0, R0, w, u), color=c, ls=ls, lw=1.3, zorder=3)
        ax.plot(w, msd_det(R0, w, u), color=c, ls=ls, lw=0.65, alpha=0.8, zorder=2)
    wg = np.logspace(1.5, 2.3, 20); ax.plot(wg, 4 * 2 * V0**2 / wg**2, **G)
    ax.text(75, 4 * 2 * V0**2 / 75**2 * 1.6, r'$\propto\omega^{-2}$', fontsize=7, color='0.35', ha='left', va='bottom')
    ax.axvline(W0, **REF)
    ax.set_xlim(1e-2, 1e3); ax.set_ylim(1e-2, 5e3)
    ax.set_xlabel(r'$\omega$', labelpad=1); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$', labelpad=2)
    style(ax); label(ax, 0)
    ax.text(0.97, 0.96, r'$r=1$', transform=ax.transAxes, ha='right', va='top', fontsize=7.5)

    # (b) vs r
    ax = axs[1]; r = np.logspace(-2, 3, 400)
    for u, c, ls in zip(UZ, C, LS):
        ax.plot(r, msd(DR0, r, W0, u), color=c, ls=ls, lw=1.3, zorder=3)
        ax.plot(r, msd_det(r, W0, u), color=c, ls=ls, lw=0.65, alpha=0.8, zorder=2)
    rs = np.logspace(-1.9, -0.9, 20); ax.plot(rs, 0.03 * A_weakr(DR0, W0) / rs, **G)
    ax.text(0.025, 0.03 * A_weakr(DR0, W0) / 0.025 * 0.12, r'$\propto r^{-1}$', fontsize=7, color='0.35', ha='left', va='top')
    rl = np.logspace(1.7, 2.8, 20); ax.plot(rl, 0.15 * 2 * V0**2 / rl**2, **G)
    ax.text(75, 0.15 * 2 * V0**2 / 75**2 * 0.6, r'$\propto r^{-2}$', fontsize=7, color='0.35', ha='right', va='top')
    ax.axvline(R0, **REF)
    ax.set_xlim(1e-2, 1e3); ax.set_ylim(1e-4, 1e8)
    ax.set_xlabel(r'$r$', labelpad=1); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$', labelpad=2)
    style(ax); label(ax, 1); sparse(ax.yaxis, [10.0**k for k in range(-4, 9, 2)])
    ax.text(0.04, 0.05, r'$\omega=10$', transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5)

    # (c) vs D_r
    ax = axs[2]; d = np.logspace(-5, 2, 400)
    for u, c, ls in zip(UZ, C, LS):
        ax.plot(d, msd(d, R0, W0, u), color=c, ls=ls, lw=1.3, zorder=3)
    dg = np.logspace(0.9, 1.9, 20); ax.plot(dg, 0.3 * V0**2 / (R0 * dg), **G)
    ax.text(5.5, 1.8, r'$\propto D_r^{-1}$', fontsize=7, color='0.35', ha='right', va='center')
    ax.axvline(DR0, **REF)
    ax.set_xlim(1e-5, 1e2); ax.set_ylim(1, 1.5e3)
    ax.set_xlabel(r'$D_r$', labelpad=1); ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$', labelpad=2)
    style(ax); label(ax, 2); sparse(ax.xaxis, [10.0**k for k in range(-4, 3, 2)])
    ax.text(0.97, 0.96, r'$r=1,\ \omega=10$', transform=ax.transAxes, ha='right', va='top', fontsize=7.5)

    # legends
    hu = [Line2D([], [], color=c, ls=ls, lw=1.3) for c, ls in zip(C, LS)]
    axs[1].legend(hu, [rf'$u_{{0z}}={u:g}$' for u in UZ], loc='upper right', bbox_to_anchor=(1.0, 1.0),
                  frameon=False, fontsize=7.5, handlelength=2.3, labelspacing=0.3, borderaxespad=0.3)
    hd = [Line2D([], [], color='0.2', lw=1.3), Line2D([], [], color='0.2', lw=0.65, alpha=0.8)]
    axs[0].legend(hd, [r'$D_r=0.1$', r'$D_r=0$'], loc='lower left', frameon=False, fontsize=7.5,
                  handlelength=2.0, labelspacing=0.3, borderaxespad=0.4)
    for ext, kw in (('pdf', {}), ('png', {'dpi': 400})):
        fig.savefig(out / f'fig7.{ext}', bbox_inches='tight', pad_inches=0.02, **kw)
    print('wrote', out / 'fig7.pdf/.png')

if __name__ == '__main__':
    main()
