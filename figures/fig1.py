"""Figure 1 (fig1 / fig:orientation_autocorr) of the paper.

(e)-(g) Exact orientation autocorrelation, Eq. (Cor_reset_full), with new Langevin
    data from simulation/cr_sim.py (exact torque rotation + geodesic noise step, 10^6 trajectories,
    dt=5e-4; slurm/final_rev/run_cr.sbatch, VACC job 5581406). Reads the 9 JSON files
    CR_w=<omega>_uz0=<u>.json from --data-dir (default slurm/final_rev/results_cr). Parameters r=1, D_r=0.5, omega=0.2,2,20, u_0z=0,0.5,1.
    Final-revision version: no header strip (info in caption); omega colours
    orange / sky blue / purple; (b) u_0z=1/2 in the house green; theta_0 arc in (a).

(a) Model schematic: particle, heading u, torque axis, reset heading u_0,
    reset to the origin.
(b) Deterministic paths at D = D_r = 0 for u_0z = 0, 1/2, 1, equal duration
    (one turn), common origin, common scale. Units v_0 = omega = 1.
(c),(d) One stochastic trajectory of Eqs. (eom_r) and (du) with Poisson
    resets, u_0z = 1/2. The same noise and the same reset times are used in
    both panels; only the reset map differs, r -> 0 in (c) and r -> a r in (d).

All 3D content is drawn through one orthographic projection so that text
stays in the plane of the page.
"""

import os
import argparse
import json
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
OUTDEF = REPO / 'figures' / 'output'
os.environ.setdefault("MPLCONFIGDIR", "/tmp/active3d-fig1-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#161616"
GREEN = "#009E73"
GRAY = "#8a8a8a"
PALE = "#c9c9c9"
SEGMENTS = ["#08306b", "#1f6fb2", "#5ba3d0", "#a1cbe6"]  # time order, dark to light

VIEW = dict(elev=22.0, azim=-38.0)
A_PARTIAL = 0.4


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def helix(uz, t):
    t = np.asarray(t, dtype=float)
    transverse = np.sqrt(max(0.0, 1.0 - float(uz) ** 2))
    return np.stack(
        [transverse * np.sin(t), transverse * (1.0 - np.cos(t)), float(uz) * t],
        axis=-1,
    )


def heading(uz, t):
    transverse = np.sqrt(max(0.0, 1.0 - float(uz) ** 2))
    return np.array([transverse * np.cos(t), transverse * np.sin(t), float(uz)])


def projector(elev, azim):
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)

    def project(pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        x1 = ca * x + sa * y
        y1 = -sa * x + ca * y
        return np.column_stack([x1, ce * z - se * y1])

    return project


def langevin(seed, T, dt, v0, omega, D, Dr, r, u0):
    """Positions relative to the last reset, one list per segment, plus headings."""
    rng = np.random.default_rng(seed)
    n = int(T / dt)
    u = np.array(u0, dtype=float)
    disp = np.zeros(3)
    segments = [[disp.copy()]]
    for _ in range(n):
        if rng.random() < r * dt:
            u = np.array(u0, dtype=float)
            disp = np.zeros(3)
            segments.append([disp.copy()])
            continue
        disp = disp + v0 * u * dt + np.sqrt(2 * D * dt) * rng.standard_normal(3)
        torque = omega * np.array([-u[1], u[0], 0.0])
        noise = np.sqrt(2 * Dr * dt) * rng.standard_normal(3)
        noise = noise - u * np.dot(u, noise)
        u = u + torque * dt - 2 * Dr * u * dt + noise
        u = u / np.linalg.norm(u)
        segments[-1].append(disp.copy())
    return [np.array(s) for s in segments]


# ----------------------------------------------------------------------
# drawing helpers
# ----------------------------------------------------------------------
def arrow(ax, p0, p1, color=INK, lw=0.95, mutation=8, ls="-", z=5):
    ax.add_patch(
        FancyArrowPatch(
            np.asarray(p0, float),
            np.asarray(p1, float),
            arrowstyle="-|>",
            mutation_scale=mutation,
            lw=lw,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            capstyle="round",
            joinstyle="round",
            zorder=z,
        )
    )


def shaded_sphere(ax, center, radius, z=6):
    n = 160
    yy, xx = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    rr = np.sqrt(xx**2 + yy**2)
    inside = rr <= 1.0
    zz = np.sqrt(np.clip(1 - rr**2, 0, 1))
    light = np.array([-0.45, 0.55, 0.70])
    light /= np.linalg.norm(light)
    lam = np.clip(xx * light[0] + yy * light[1] + zz * light[2], 0, 1)
    shade = 0.42 + 0.58 * lam
    spec = np.clip(lam, 0, 1) ** 24
    base = np.array([0.80, 0.80, 0.82])
    rgb = base[None, None, :] * shade[..., None] + 0.55 * spec[..., None]
    rgb = np.clip(rgb, 0, 1)
    img = np.dstack([rgb, inside.astype(float)])
    cx, cy = center
    ax.imshow(
        img,
        extent=[cx - radius, cx + radius, cy - radius, cy + radius],
        origin="lower",
        interpolation="bilinear",
        zorder=z,
    )
    ax.add_patch(Circle(center, radius, fill=False, ec="#5b5b5b", lw=0.5, zorder=z + 1))


def fit_axes(fig, slot, xlim, ylim):
    left, bottom, width, height = slot
    fw, fh = fig.get_size_inches()
    data_aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    slot_aspect = (width * fw) / (height * fh)
    if slot_aspect > data_aspect:
        ax_h, ax_w = height, height * (fh / fw) * data_aspect
    else:
        ax_w, ax_h = width, width * (fw / fh) / data_aspect
    ax = fig.add_axes([left + 0.5 * (width - ax_w), bottom + (height - ax_h), ax_w, ax_h])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def triad(ax, proj, origin=(0, 0, 0), length=1.0, labels=("$x$", "$y$", "$z$"), lw=0.6):
    o = np.asarray(origin, float)
    for v, lab in zip(np.eye(3), labels):
        seg = proj([o, o + length * v])
        ax.plot(seg[:, 0], seg[:, 1], color=GRAY, lw=lw, zorder=1)
        if lab:
            tip = proj([o + (length + 0.16) * v])[0]
            ax.text(tip[0], tip[1], lab, color=GRAY, fontsize=7, ha="center", va="center")


# ----------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------
def draw_schematic(ax, proj):
    uz = 0.5
    u0 = heading(uz, 0.0)
    t_p = 3.55
    arc = helix(uz, np.linspace(0.0, t_p, 300))
    P = arc[-1]
    uP = heading(uz, t_p)

    o = proj([[0, 0, 0]])[0]
    triad(ax, proj, length=1.25, labels=("$x$", "$y$", None), lw=0.6)
    # torque axis through the origin, with the sense of rotation
    z_top = 3.35
    zaxis = proj([[0, 0, 0], [0, 0, z_top - 0.45]])
    ax.plot(zaxis[:, 0], zaxis[:, 1], color=GRAY, lw=0.6, zorder=1)
    arrow(ax, zaxis[-1], proj([[0, 0, z_top]])[0], color=INK, lw=1.0, mutation=8)
    ring_h, ring_r = z_top - 0.62, 0.36
    phi = np.linspace(-0.30 * np.pi, 1.10 * np.pi, 120)
    ring = proj(np.column_stack([ring_r * np.cos(phi), ring_r * np.sin(phi), np.full_like(phi, ring_h)]))
    ax.plot(ring[:, 0], ring[:, 1], color=INK, lw=0.8, zorder=4)
    arrow(ax, ring[-6], ring[-1], color=INK, lw=0.8, mutation=6)
    ztip = proj([[0, 0, z_top]])[0]
    ax.text(ztip[0] + 0.12, ztip[1], r"$\boldsymbol{\omega}$", fontsize=9, ha="left", va="center")

    # reset heading at the origin
    u0_tip = proj([0.95 * u0])[0]
    arrow(ax, o, u0_tip, color=INK, lw=1.0, mutation=8, z=6)
    ax.text(u0_tip[0] + 0.07, u0_tip[1] - 0.02, r"$\mathbf{u}_0$", fontsize=9, ha="left", va="top")
    # polar angle of the reset heading, u_0z = cos(theta_0)
    th0 = np.arccos(uz); ss = np.linspace(0.0, 1.0, 40)
    e1 = u0 - uz * np.array([0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    arc0 = proj(np.array([0.42 * (np.cos(s_ * th0) * np.array([0, 0, 1.0]) + np.sin(s_ * th0) * e1) for s_ in ss]))
    ax.plot(arc0[:, 0], arc0[:, 1], color=INK, lw=0.6, zorder=5)
    mid = proj([0.62 * (np.cos(0.5 * th0) * np.array([0, 0, 1.0]) + np.sin(0.5 * th0) * e1)])[0]
    ax.text(mid[0], mid[1], r"$\theta_0$", fontsize=8, ha="center", va="center", zorder=6)

    # path from the last reset to the present position
    curve = proj(arc)
    ax.plot(curve[:, 0], curve[:, 1], color=BLUE, lw=1.3, zorder=3, solid_capstyle="round")
    ax.scatter([o[0]], [o[1]], s=16, color=INK, zorder=7, linewidths=0)

    # particle, heading, precession cone
    Pp = proj([P])[0]
    shaded_sphere(ax, Pp, 0.20)
    L = 1.0
    tip = proj([P + L * uP])[0]
    arrow(ax, Pp, tip, color=INK, lw=1.05, mutation=8, z=8)
    ax.text(tip[0] - 0.06, tip[1] + 0.06, r"$\mathbf{u}$", fontsize=9, ha="right", va="bottom")
    cone_r = np.sqrt(1 - uz**2) * L
    phi = np.linspace(0, 2 * np.pi, 200)
    cone = proj(np.column_stack([P[0] + cone_r * np.cos(phi), P[1] + cone_r * np.sin(phi), np.full_like(phi, P[2] + uz * L)]))
    ax.plot(cone[:, 0], cone[:, 1], color=BLUE, lw=0.75, ls=(0, (2.2, 1.6)), zorder=4)
    axis_seg = proj([P, P + np.array([0, 0, 1.2 * L])])
    ax.plot(axis_seg[:, 0], axis_seg[:, 1], color=GRAY, lw=0.55, ls=(0, (1.0, 1.4)), zorder=4)
    k = 40
    arrow(ax, cone[k - 4], cone[k], color=BLUE, lw=0.75, mutation=6)

    # reset jump, labelled on the side away from the path
    arrow(ax, Pp, o, color=ORANGE, lw=1.05, mutation=9, ls=(0, (3.2, 1.7)), z=5)
    m = 0.45 * Pp + 0.55 * o
    ax.text(m[0] - 0.16, m[1] + 0.02, "reset", color=ORANGE, fontsize=8, ha="right", va="center")

    pts = np.vstack([curve, cone, zaxis, ring, u0_tip[None], tip[None], proj([[1.4, 0, 0], [0, 1.4, 0]])])
    return (pts[:, 0].min() - 0.55, pts[:, 0].max() + 0.55), (pts[:, 1].min() - 0.30, pts[:, 1].max() + 0.25)


def draw_paths(ax, proj):
    t = np.linspace(0.0, 2 * np.pi, 700)
    cases = [(0.0, BLUE, r"$u_{0z}=0$"), (0.5, GREEN, r"$u_{0z}=1/2$"), (1.0, ORANGE, r"$u_{0z}=1$")]
    o = proj([[0, 0, 0]])[0]
    triad(ax, proj, length=1.15, labels=("$x$", "$y$", None), lw=0.55)
    all_pts = []
    for uz, color, label in cases:
        pts = proj(helix(uz, t))
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.3, zorder=4, solid_capstyle="round")
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=15, facecolors="white", edgecolors=color, linewidths=0.8, zorder=6)
        all_pts.append(pts)
        if uz == 0.0:
            k = np.argmin(pts[:, 1])
            ax.text(pts[k, 0], pts[k, 1] - 0.14, label, color=color, fontsize=8, ha="center", va="top")
        elif uz == 0.5:
            k = np.argmin(pts[:, 0])
            ax.text(pts[k, 0] - 0.12, pts[k, 1], label, color=color, fontsize=8, ha="right", va="center")
        else:
            ax.text(pts[-1, 0] + 0.14, pts[-1, 1], label, color=color, fontsize=8, ha="left", va="center")
    ax.scatter([o[0]], [o[1]], s=14, color=INK, zorder=7, linewidths=0)
    pts = np.vstack(all_pts)
    return (pts[:, 0].min() - 1.45, pts[:, 0].max() + 1.25), (pts[:, 1].min() - 0.75, pts[:, 1].max() + 0.35)


def draw_trajectory(ax, proj, segments, a):
    o = proj([[0, 0, 0]])[0]
    anchor = np.zeros(3)
    all_pts = []
    landing = []
    for k, seg in enumerate(segments):
        pts3 = anchor + seg
        pts = proj(pts3)
        ax.plot(pts[:, 0], pts[:, 1], color=SEGMENTS[k % len(SEGMENTS)], lw=1.15, zorder=3 + k, solid_capstyle="round")
        all_pts.append(pts)
        end = pts3[-1]
        if k < len(segments) - 1:
            new_anchor = a * end
            arrow(ax, proj([end])[0], proj([new_anchor])[0], color=ORANGE, lw=0.9, mutation=7, ls=(0, (2.8, 1.6)), z=6)
            if a > 0:
                landing.append(proj([new_anchor])[0])
            anchor = new_anchor
    ax.scatter([o[0]], [o[1]], s=16, color=INK, zorder=8, linewidths=0)
    if landing:
        landing = np.array(landing)
        ax.scatter(landing[:, 0], landing[:, 1], s=12, color=ORANGE, zorder=8, linewidths=0)
    triad(ax, proj, length=1.6, labels=(None, None, None), lw=0.5)
    return np.vstack(all_pts)


def correlation(t, Dr, omega, r, uz):
    lam = r + 2 * Dr
    decay = np.exp(-lam * t)
    return (decay * (uz**2 + (1 - uz**2) * np.cos(omega*t))
            + r*uz**2/lam * (1-decay)
            + r*(1-uz**2)/(lam**2+omega**2)
            * (decay*(-lam*np.cos(omega*t)+omega*np.sin(omega*t))+lam))


def draw_correlations(fig, data_dir):
    """Exact resetting curves and the new exact-rotation Cartesian Langevin data."""
    from matplotlib.lines import Line2D
    colors = ["#E69F00", "#56B4E9", "#8822CC"]
    styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    omegas = [0.2, 2.0, 20.0]
    t = np.linspace(0, 2, 1601)
    handles = [Line2D([], [], color=c, ls=s, lw=1.15, marker=m, markersize=3.2,
                     markerfacecolor="white", markeredgewidth=0.7)
               for c,s,m in zip(colors,styles,markers)]
    labels = [r"$\omega=0.2<r+2D_r$", r"$\omega=2=r+2D_r$", r"$\omega=20>r+2D_r$"]
    for i, uz in enumerate([0.0, 0.5, 1.0]):
        ax = fig.add_axes([0.080 + i*0.305, 0.085, 0.270, 0.300])
        for j, (w, col, style, marker) in enumerate(zip(omegas, colors, styles, markers)):
            ax.plot(t, correlation(t, 0.5, w, 1.0, uz), color=col, ls=style, lw=1.2, zorder=2)
            J = json.load(open(data_dir / f"CR_w={w:g}_uz0={uz:g}.json"))
            p = J["params"]
            assert abs(p["omega"] - w) < 1e-12 and abs(p["uz0"] - uz) < 1e-12 and p["Dr"] == 0.5 and p["r"] == 1.0
            ts, Cs, Es = (np.asarray(J[k]) for k in ("t", "C", "C_err"))
            # one symbol every 0.1 (every 0.04 for omega=20), staggered so coincident curves stay visible
            k0, stride = [(0, 10), (5, 10), (2, 4)][j]
            sel = np.arange(k0, len(ts), stride)
            sel = sel[ts[sel] <= 2.0 + 1e-9]
            ax.plot(ts[sel], Cs[sel], ls="none", marker=marker, ms=3.0,
                    mfc="white", mec=col, mew=0.65, zorder=3)
            assert np.all(Es[sel] < 0.01)  # error bars are far smaller than the symbols
        ax.set(xlim=(-0.04,2.04), ylim=(-0.8,1.1), xticks=[0,0.5,1,1.5,2],
               yticks=[-0.5,0,0.5,1])
        ax.tick_params(direction="in", top=True, right=True, length=2.5, width=0.6, labelsize=7.5)
        for spine in ax.spines.values(): spine.set_linewidth(0.6)
        ax.set_xlabel(r"$t$", fontsize=9, labelpad=1)
        if i == 0: ax.set_ylabel(r"$C_r(t)$", fontsize=9, labelpad=2)
        else: ax.tick_params(labelleft=False)
        ax.text(0.96,0.94,f"({chr(ord('e')+i)})",transform=ax.transAxes,
                ha="right",va="top",fontsize=9.5,fontweight="bold",color=INK)
        ax.text(0.51,0.94,rf"$u_{{0z}}={uz:g}$",transform=ax.transAxes,
                ha="center",va="top",fontsize=8.5,color=INK)
        if i == 2:
            ax.legend(handles,labels,loc="lower right",fontsize=6.6,frameon=False,
                      handlelength=2,handletextpad=0.5,borderaxespad=0.55,labelspacing=0.45)


def main():
    parser = argparse.ArgumentParser(description="Regenerate merged Figure 1 (a)-(g).")
    parser.add_argument("--data-dir", type=Path,
        default=REPO / 'slurm' / 'final_rev' / 'results_cr')
    parser.add_argument("--output-dir", type=Path, default=OUTDEF)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    proj = projector(**VIEW)
    fig = plt.figure(figsize=(7.05, 5.4))

    # One stochastic trajectory, reused for complete and partial resetting.
    # Seed 332 gives four segments of nearly equal length (about 10 each).
    segments = langevin(
        seed=332,
        T=40.0,
        dt=0.002,
        v0=1.0,
        omega=1.0,
        D=0.002,
        Dr=0.012,
        r=0.10,
        u0=heading(0.5, 0.0),
    )

    # measure trajectories first so (c) and (d) share one scale
    ghost = fig.add_axes([0, 0, 0.01, 0.01])
    ghost.axis("off")
    pc = draw_trajectory(ghost, proj, segments, 0.0)
    ghost.clear()
    ghost.axis("off")
    pp = draw_trajectory(ghost, proj, segments, A_PARTIAL)
    ghost.remove()
    both = np.vstack([pc, pp])
    xlim_t = (both[:, 0].min() - 0.5, both[:, 0].max() + 0.5)
    ylim_t = (both[:, 1].min() - 0.5, both[:, 1].max() + 0.6)

    top = 0.86
    height = 0.84
    slots = {
        "a": (0.005, top - height, 0.300, height),
        "b": (0.315, top - height, 0.215, height),
        "c": (0.540, top - height, 0.230, height),
        "d": (0.770, top - height, 0.230, height),
    }

    slots = {key: (x, 0.445 + 0.555*y, w, 0.555*h)
             for key, (x,y,w,h) in slots.items()}

    ghost = fig.add_axes([0, 0, 0.01, 0.01])
    ghost.axis("off")
    lim_a = draw_schematic(ghost, proj)
    ghost.clear()
    ghost.axis("off")
    lim_b = draw_paths(ghost, proj)
    ghost.remove()

    ax_a = fit_axes(fig, slots["a"], *lim_a)
    draw_schematic(ax_a, proj)
    ax_b = fit_axes(fig, slots["b"], *lim_b)
    draw_paths(ax_b, proj)
    ax_c = fit_axes(fig, slots["c"], xlim_t, ylim_t)
    draw_trajectory(ax_c, proj, segments, 0.0)
    ax_d = fit_axes(fig, slots["d"], xlim_t, ylim_t)
    draw_trajectory(ax_d, proj, segments, A_PARTIAL)

    for key, letter in zip("abcd", ["(a)", "(b)", "(c)", "(d)"]):
        left = slots[key][0]
        fig.text(left + 0.004, 0.985, letter, fontsize=9.5, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(slots["b"][0] + 0.5 * slots["b"][2], 0.985, r"$D=D_r=0$", fontsize=8, ha="center", va="top", color=INK)
    fig.text(slots["c"][0] + 0.5 * slots["c"][2], 0.985, r"complete, $a=0$", fontsize=8, ha="center", va="top", color=INK)
    fig.text(slots["d"][0] + 0.5 * slots["d"][2], 0.985, r"partial, $a=0.4$", fontsize=8, ha="center", va="top", color=INK)

    draw_correlations(fig, args.data_dir)
    fig.savefig(args.output_dir / "fig1_final_rev.pdf", bbox_inches="tight", pad_inches=0.025,
                metadata={"Title": "Figure 1: active particle under torque and stochastic resetting"})
    fig.savefig(args.output_dir / "fig1_final_rev.png", dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Saved Figure 1 to {args.output_dir}; trajectory segments: {len(segments)}")



if __name__ == "__main__":
    main()
