"""Figure 8 (appendix): steady position distributions under complete and partial resetting.
Panels: (a) |r|^2 P(|r|), (b) and (c) the scaled radial density P(s), with Kst in the legends.
Parameters as Figs. 2 and 4: r=1, omega=2.5, D=1, v0=10, u0z=0; partial resetting at D_r=0.5.
Samples (not in git): data/posdist/samples_Dr=<Dr>.npy and samples_Dr=<Dr>_a=<a>.npy,
each an (N, 3) array of steady positions. The manuscript rendering is figures/output/fig8.pdf.
Usage: python figures/fig8.py [--samples data/posdist] [--out figures/output]
"""
import argparse
import sys
from pathlib import Path
import numpy as np
from kst_style import apply_rc, style
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'simulation'))
sys.path.insert(0, str(REPO / 'theory'))
from partial_reset_kurtosis_sim import theory
from hierarchy import solve

C = ['#0072B2', '#009E73', '#D55E00', '#CC79A7', '#E69F00']
LS = ['-', '--', ':', '-.', (0, (5, 1.5, 1, 1.5, 1, 1.5))]

def load(samples, Dr, a=0.0):
    name = f'samples_Dr={Dr:g}.npy' if a == 0 else f'samples_Dr={Dr:g}_a={a:g}.npy'
    path = Path(samples) / name
    if not path.exists():
        raise SystemExit(f'missing {path}. Position-sample pools are not in git; '
                         'the manuscript figure is figures/output/fig8.pdf.')
    return np.load(path).astype(float)

def msd_th(Dr, a=0.0):
    return theory(Dr, a, 0.0, 1.0, 2.5, 1.0, 10.0)['msd']

def K_th(Dr, a=0.0):
    return solve(r=1.0, D=1.0, Dr=Dr, omega=2.5, v0=10.0, uz0=0.0, a=a)['Kst']

def label(ax, k, x=0.95, y=0.95, ha='right'):
    ax.text(x, y, rf'$\mathrm{{({chr(97 + k)})}}$', transform=ax.transAxes, ha=ha, va='top',
            fontsize=9.5, zorder=10)

def radial_pdf(rr, edges, nmin=25):
    h, e = np.histogram(rr, bins=edges)
    c = 0.5 * (e[1:] + e[:-1])
    p = h / (len(rr) * np.diff(e))
    p[h < nmin] = np.nan
    return c, p

def P_gauss(s):
    """3D isotropic Gaussian with <s^2> = 1."""
    return np.sqrt(54 / np.pi) * s**2 * np.exp(-1.5 * s**2)

def scaled(ax, samples, cases, smax, k, title, log=True, lloc='lower left', lanchor=None):
    style(ax)
    s_edges = np.linspace(0, smax, 181)
    sg = np.linspace(0, smax, 400)
    ax.plot(sg, P_gauss(sg), color='0.45', lw=0.8, ls=(0, (1, 1)), label=r'Gaussian ($0$)', zorder=1)
    for i, (Dr, a, lab) in enumerate(cases):
        X = load(samples, Dr, a)
        rr = np.sqrt((X**2).sum(1))
        s = rr / np.sqrt((rr**2).mean())
        c, p = radial_pdf(s, s_edges)
        ax.plot(c, p, color=C[i], ls=LS[i], lw=1.0, label=lab)
    ax.set_yscale('log' if log else 'linear')
    ax.set_xlim(0, smax)
    ax.set_xlabel(r'$s=|\mathbf{r}|/\langle\mathbf{r}^2\rangle^{1/2}$', labelpad=1)
    ax.set_ylabel(r'$P(s)$', labelpad=1)
    ax.legend(title=title, title_fontsize=6.5, frameon=False, fontsize=6.5, handlelength=2.2,
              labelspacing=0.25, loc=lloc, bbox_to_anchor=lanchor)
    label(ax, k)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=Path, default=REPO / 'data' / 'posdist')
    p.add_argument('--out', type=Path, default=REPO / 'figures' / 'output')
    A = p.parse_args()
    apply_rc()
    fig = plt.figure(figsize=(7.05, 2.15))
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.985, bottom=0.18, top=0.975, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0]); style(ax)
    DRS_D = [1e-3, 0.1, 0.33, 2.0, 10.0]
    edges = np.linspace(0, 60, 241)
    for i, Dr in enumerate(DRS_D):
        X = load(A.samples, Dr)
        c, pdf = radial_pdf(np.sqrt((X**2).sum(1)), edges)
        dr = r'10^{-3}' if Dr == 1e-3 else f'{Dr:g}'
        ax.plot(c, c**2 * pdf, color=C[i], ls=LS[i], lw=1.0, label=rf'${dr}$ $({msd_th(Dr):.0f})$')
    ax.set_xlim(0, 30); ax.set_ylim(0, None)
    ax.set_xlabel(r'$|\mathbf{r}|$', labelpad=1)
    ax.set_ylabel(r'$|\mathbf{r}|^{2}P(|\mathbf{r}|)$', labelpad=1)
    ax.legend(title=r'$D_r$ $(\langle\mathbf{r}^2\rangle_r^{\rm st})$', title_fontsize=6.5, frameon=False,
              fontsize=6.5, handlelength=2.2, labelspacing=0.25, loc='upper right', bbox_to_anchor=(1.0, 0.88))
    label(ax, 0)

    ax = fig.add_subplot(gs[0, 1])
    scaled(ax, A.samples,
           [(1e-3, 0, rf'$D_r=10^{{-3}}$ $({K_th(1e-3):.2f})$'),
            (0.1, 0, rf'$D_r=0.1$ $({K_th(0.1):.2f})$'),
            (100.0, 0, rf'$D_r=100$ $({K_th(100.0):.2f})$')],
           5.0, 1, r'$a=0$ $(\mathcal{K}^{\rm st})$', lloc='lower left', lanchor=(0.0, 0.0))
    ax.set_ylim(1e-5, 4)

    ax = fig.add_subplot(gs[0, 2])
    scaled(ax, A.samples,
           [(0.5, 0.0, rf'$a=0$ $({K_th(0.5):.2f})$'),
            (0.5, 0.6, rf'$a=0.6$ $({K_th(0.5, 0.6):.2f})$'),
            (0.5, 0.9, rf'$a=0.9$ $({K_th(0.5, 0.9):.2f})$')],
           3.0, 2, r'$D_r=0.5$ $(\mathcal{K}^{\rm st})$', log=False, lloc='upper right', lanchor=(1.0, 0.88))
    ax.set_ylim(0, 2.1)
    ins = ax.inset_axes([0.60, 0.10, 0.36, 0.36])
    X = load(A.samples, 0.5, 0.9)
    Hh, xe, ye = np.histogram2d(X[:, 0], X[:, 1], bins=100, range=[[-60, 60], [-60, 60]], density=True)
    cm2 = plt.get_cmap('magma_r').copy()
    cm2.set_under('white')
    ins.pcolormesh(xe, ye, Hh.T, norm=PowerNorm(0.5, vmin=1e-3 * Hh.max(), vmax=Hh.max()),
                   cmap=cm2, rasterized=True)
    ins.plot([0], [0], marker='+', color=C[0], ms=5, mew=0.9)
    ins.set_aspect('equal'); ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.5)
    ins.text(0.05, 0.95, r'$a=0.9$: $\rho(x,y)$', transform=ins.transAxes, fontsize=5.5, va='top')
    A.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(A.out / 'fig8.pdf', dpi=400, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(A.out / 'fig8.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
    print('wrote', A.out / 'fig8.pdf')

if __name__ == '__main__':
    main()
