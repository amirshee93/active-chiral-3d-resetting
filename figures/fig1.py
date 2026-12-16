"""Fig. 1 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting'.
(a) model schematic, (b) deterministic helical paths (D = D_r = 0), (c),(d) sample Langevin trajectories under
complete (a=0) and partial (a=0.4) resetting, (e)-(g) orientation correlation C_r(t) for u0z = 0, 0.5, 1 and
omega/r = 0.2, 2, 20 (theory lines, Langevin symbols).
Data: data/fig1/results_cr/CR_w=<omega>_uz0=<u>.json, written by simulation/cr_sim.py (slurm/complete_reset).
Usage (repo root): python figures/fig1.py   ->  figures/output/fig1.{pdf,png}
"""
import json, argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ORANGE = "#D55E00"                       # reset jumps / landing points ONLY
BLUE = "#0072B2"                         # deterministic path in (a)
INK = "#161616"
GRAY = "#8a8a8a"
SEGMENTS = ["#08306b", "#1f6fb2", "#5ba3d0", "#a1cbe6"]      # time order, dark -> light (single hue)
ALIGN = {0.0: "#00897B", 0.5: "#6A3D9A", 1.0: "#C2185B"}      # (b): teal, purple, magenta
OMEGA = {0.2: "#E3B31A", 1.0: "#8F7A12", 2.0: "#5C3A05", 20.0: "#1A1A1A"}  # (e)-(g): gold -> brown -> black
VIEW = dict(elev=22.0, azim=-38.0)
A_PARTIAL = 0.4
FS = 7.5          # minimum font size
W, H = 5.9, 5.45  # inches (final size)


# ---------------------------------------------------------------- geometry
def helix(uz, t):
    t = np.asarray(t, dtype=float)
    tr = np.sqrt(max(0.0, 1.0 - float(uz) ** 2))
    return np.stack([tr * np.sin(t), tr * (1.0 - np.cos(t)), float(uz) * t], axis=-1)


def heading(uz, t):
    tr = np.sqrt(max(0.0, 1.0 - float(uz) ** 2))
    return np.array([tr * np.cos(t), tr * np.sin(t), float(uz)])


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


# ---------------------------------------------------------------- drawing helpers
def arrow(ax, p0, p1, color=INK, lw=0.95, mutation=8, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(np.asarray(p0, float), np.asarray(p1, float), arrowstyle="-|>",
                                 mutation_scale=mutation, lw=lw, color=color, linestyle=ls, shrinkA=0,
                                 shrinkB=0, capstyle="round", joinstyle="round", zorder=z))


def shaded_sphere(ax, center, radius, z=6, n=700):
    """Lit sphere: blue-grey base, Lambert diffuse with a soft terminator, rim darkening, Blinn-Phong
    specular highlight, plus a faint soft drop shadow.  Embedded as a high-resolution RGBA raster."""
    cx, cy = center
    pad = 1.35                                   # raster covers the sphere plus room for the soft shadow
    yy, xx = np.mgrid[-pad:pad:n * 1j, -pad:pad:n * 1j]
    rr2 = xx**2 + yy**2
    rr = np.sqrt(rr2)
    zz = np.sqrt(np.clip(1 - rr2, 0, 1))
    N = np.stack([xx, yy, zz], -1)
    light = np.array([-0.50, 0.58, 0.64]); light /= np.linalg.norm(light)
    ndl = np.clip(N @ light, -1, 1)
    diffuse = np.clip(ndl, 0, 1)
    soft = np.clip((ndl + 0.18) / 1.18, 0, 1) ** 1.15          # wrapped lighting: soft terminator
    half = light + np.array([0, 0, 1.0]); half /= np.linalg.norm(half)
    spec = np.clip(N @ half, 0, 1) ** 70
    rim = 1.0 - 0.30 * np.clip((rr - 0.55) / 0.45, 0, 1) ** 2   # darker limb
    base = np.array([0.66, 0.73, 0.83])                         # subtle blue-grey tint
    shade = (0.30 + 0.70 * soft) * rim
    rgb = base[None, None, :] * shade[..., None] * 1.28 + 0.10 * (1 - diffuse)[..., None] * np.array([0.05, 0.08, 0.16])
    rgb = rgb + 0.85 * spec[..., None] * (rr2 < 1)[..., None]
    rgb = np.clip(rgb, 0, 1)
    edge = np.clip((1.0 - rr) * radius * n / (2 * pad) * 2.0, 0, 1)    # ~1 px anti-aliased edge
    alpha = edge
    # soft contact-style shadow, offset down-right of the sphere
    sh = np.exp(-(((xx - 0.22) ** 2 + (yy + 0.80) ** 2 / 0.30) / 0.20))
    sh_alpha = 0.30 * sh * (1 - edge)
    img = np.zeros((n, n, 4))
    img[..., :3] = rgb * edge[..., None] + np.array([0.25, 0.28, 0.34]) * (1 - edge[..., None])
    img[..., 3] = np.clip(alpha + sh_alpha, 0, 1)
    ext = [cx - pad * radius, cx + pad * radius, cy - pad * radius, cy + pad * radius]
    ax.imshow(img, extent=ext, origin="lower", interpolation="lanczos", zorder=z)
    ax.add_patch(Circle(center, radius, fill=False, ec="#4a5260", lw=0.45, zorder=z + 1))


def fit_axes(fig, slot_in, xlim, ylim):
    """slot_in = (left, bottom, width, height) in inches; equal-aspect axes anchored top-centre."""
    l, b, w, h = slot_in
    fw, fh = fig.get_size_inches()
    da = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    if w / h > da:
        ah, aw = h, h * da
    else:
        aw, ah = w, w / da
    ax = fig.add_axes([(l + 0.5 * (w - aw)) / fw, (b + (h - ah)) / fh, aw / fw, ah / fh])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return ax


def triad(ax, proj, origin=(0, 0, 0), length=1.0, labels=("$x$", "$y$", "$z$"), lw=0.6, fs=FS, color=GRAY):
    o = np.asarray(origin, float)
    for v, lab in zip(np.eye(3), labels):
        seg = proj([o, o + length * v])
        ax.plot(seg[:, 0], seg[:, 1], color=color, lw=lw, zorder=1)
        if lab:
            tip = proj([o + (length + 0.16) * v])[0]
            ax.text(tip[0], tip[1], lab, color=color, fontsize=fs, ha="center", va="center")


# ---------------------------------------------------------------- panels (a)-(d)
def draw_schematic(ax, proj):
    uz = 0.5
    u0 = heading(uz, 0.0)
    t_p = 3.55
    arc = helix(uz, np.linspace(0.0, t_p, 300))
    P = arc[-1]
    uP = heading(uz, t_p)
    o = proj([[0, 0, 0]])[0]
    zhat = np.array([0, 0, 1.0])
    triad(ax, proj, length=1.25, labels=("$x$", "$y$", None), lw=0.6, fs=8)
    # torque axis with sense of rotation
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
    ax.text(ztip[0] + 0.12, ztip[1] - 0.02, r"$\boldsymbol{\omega}=\omega\widehat{\mathbf{z}}$", fontsize=9.5,
            ha="left", va="center")
    # reset heading u0-hat at the origin, polar angle theta_0
    u0_tip = proj([0.95 * u0])[0]
    arrow(ax, o, u0_tip, color=INK, lw=1.0, mutation=8, z=6)
    ax.text(u0_tip[0] + 0.07, u0_tip[1] - 0.05, r"$\widehat{\mathbf{u}}_0$", fontsize=10, ha="left", va="top")
    th0 = np.arccos(uz); ss = np.linspace(0.0, 1.0, 40)
    e1 = u0 - uz * zhat; e1 /= np.linalg.norm(e1)
    on_arc = lambda rad, s_: rad * (np.cos(s_ * th0) * zhat + np.sin(s_ * th0) * e1)
    arc0 = proj(np.array([on_arc(0.50, s_) for s_ in ss]))
    ax.plot(arc0[:, 0], arc0[:, 1], color=INK, lw=0.7, zorder=5)
    lab = proj([on_arc(0.80, 0.42)])[0]
    ax.text(lab[0], lab[1], r"$\theta_0$", fontsize=9.5, ha="center", va="center", zorder=6)
    # path since the last reset
    curve = proj(arc)
    ax.plot(curve[:, 0], curve[:, 1], color=BLUE, lw=1.3, zorder=3, solid_capstyle="round")
    ax.scatter([o[0]], [o[1]], s=16, color=INK, zorder=7, linewidths=0)
    # particle, heading, (lighter) precession cone
    Pp = proj([P])[0]
    R_SPH = 0.28
    shaded_sphere(ax, Pp, R_SPH)
    L = 1.0
    tip = proj([P + L * uP])[0]
    dirv = (tip - Pp) / np.linalg.norm(tip - Pp)
    arrow(ax, Pp + 0.72 * R_SPH * dirv, tip, color=INK, lw=1.05, mutation=8, z=8)
    ax.text(tip[0] - 0.06, tip[1] + 0.06, r"$\widehat{\mathbf{u}}$", fontsize=10, ha="right", va="bottom")
    cone_r = np.sqrt(1 - uz**2) * L
    phi = np.linspace(0, 2 * np.pi, 200)
    cone = proj(np.column_stack([P[0] + cone_r * np.cos(phi), P[1] + cone_r * np.sin(phi),
                                 np.full_like(phi, P[2] + uz * L)]))
    ax.plot(cone[:, 0], cone[:, 1], color=BLUE, lw=0.6, alpha=0.45, ls=(0, (1.6, 1.8)), zorder=2)
    axis_seg = proj([P, P + np.array([0, 0, 1.2 * L])])
    ax.plot(axis_seg[:, 0], axis_seg[:, 1], color=GRAY, lw=0.5, alpha=0.7, ls=(0, (1.0, 1.4)), zorder=4)
    k = 150
    arrow(ax, cone[k - 4], cone[k], color=BLUE, lw=0.7, mutation=6)
    # reset jump
    arrow(ax, Pp, o, color=ORANGE, lw=1.05, mutation=9, ls=(0, (3.2, 1.7)), z=5)
    m = 0.45 * Pp + 0.55 * o
    ax.text(m[0] - 0.16, m[1] + 0.02, "reset", color=ORANGE, fontsize=8.5, ha="right", va="center")
    pts = np.vstack([curve, cone, zaxis, ring, u0_tip[None], tip[None], proj([[1.4, 0, 0], [0, 1.4, 0]]),
                     (ztip + np.array([1.55, 0.0]))[None]])
    return (pts[:, 0].min() - 0.25, pts[:, 0].max() + 0.05), (pts[:, 1].min() - 0.15, pts[:, 1].max() + 0.10)


def draw_paths(ax, proj):
    t = np.linspace(0.0, 2 * np.pi, 700)
    cases = [(0.0, r"$u_{0z}=0$"), (0.5, r"$u_{0z}=1/2$"), (1.0, r"$u_{0z}=1$")]
    o = proj([[0, 0, 0]])[0]
    zlen = 7.0
    zax = proj([[0, 0, 0], [0, 0, zlen]])                  # faint z axis
    ax.plot(zax[:, 0], zax[:, 1], color="#b8b8b8", lw=0.6, zorder=1)
    arrow(ax, proj([[0, 0, zlen - 0.45]])[0], zax[-1], color="#b8b8b8", lw=0.6, mutation=6, z=1)
    ax.text(zax[-1, 0] + 0.2, zax[-1, 1], r"$z$", color=GRAY, fontsize=FS + 0.5, ha="left", va="center")
    triad(ax, proj, length=1.15, labels=("$x$", "$y$", None), lw=0.55, fs=FS + 0.5)
    all_pts = [zax]
    for uz, label in cases:
        col = ALIGN[uz]
        pts = proj(helix(uz, t))
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.3, zorder=4, solid_capstyle="round")
        ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=15, facecolors="white", edgecolors=col, linewidths=0.8, zorder=6)
        all_pts.append(pts)
        if uz == 0.0:
            k = np.argmin(pts[:, 1])
            ax.text(pts[k, 0], pts[k, 1] - 0.14, label, color=col, fontsize=8, ha="center", va="top")
        elif uz == 0.5:
            k = np.argmin(pts[:, 0])
            ax.text(pts[k, 0] - 0.12, pts[k, 1], label, color=col, fontsize=8, ha="right", va="center")
        else:
            ax.text(pts[-1, 0] + 0.16, pts[-1, 1] - 0.45, label, color=col, fontsize=8, ha="left", va="center")
    ax.scatter([o[0]], [o[1]], s=14, color=INK, zorder=7, linewidths=0)
    pts = np.vstack(all_pts)
    return (pts[:, 0].min() - 1.55, pts[:, 0].max() + 1.35), (pts[:, 1].min() - 0.75, pts[:, 1].max() + 0.35)


def draw_trajectory(ax, proj, segments, a, zlen=None):
    o = proj([[0, 0, 0]])[0]
    anchor = np.zeros(3)
    all_pts, landing = [], []
    for k, seg in enumerate(segments):
        pts3 = anchor + seg
        pts = proj(pts3)
        ax.plot(pts[:, 0], pts[:, 1], color=SEGMENTS[k % len(SEGMENTS)], lw=1.15, zorder=3 + k, solid_capstyle="round")
        all_pts.append(pts)
        end = pts3[-1]
        if k < len(segments) - 1:
            new_anchor = a * end
            arrow(ax, proj([end])[0], proj([new_anchor])[0], color=ORANGE, lw=0.9, mutation=7, ls=(0, (2.8, 1.6)), z=6)
            landing.append(proj([new_anchor])[0])
            anchor = new_anchor
    landing = np.array(landing)
    if a > 0:       # orange dots at the landing points
        ax.scatter(landing[:, 0], landing[:, 1], s=14, color=ORANGE, zorder=9, linewidths=0)
        ax.scatter([o[0]], [o[1]], s=16, color=INK, zorder=10, linewidths=0)
    else:           # every reset lands on the origin: orange ring around the start dot
        ax.scatter([o[0]], [o[1]], s=44, facecolors=ORANGE, zorder=8, linewidths=0)
        ax.scatter([o[0]], [o[1]], s=15, color=INK, zorder=10, linewidths=0)
    # x, y thin; z axis clearly visible with an arrow and label
    triad(ax, proj, length=1.6, labels=("$x$", "$y$", None), lw=0.5, fs=FS + 0.5)
    allp = np.vstack(all_pts)
    ztop = zlen if zlen is not None else allp[:, 1].max() * 0.9
    zseg = proj([[0, 0, 0], [0, 0, ztop]])
    ax.plot(zseg[:, 0], zseg[:, 1], color="#444444", lw=0.9, zorder=2)
    arrow(ax, proj([[0, 0, ztop - 0.5]])[0], zseg[-1], color="#444444", lw=0.9, mutation=7, z=2)
    ax.text(zseg[-1, 0], zseg[-1, 1] + 0.2, r"$z$", color="#444444", fontsize=FS + 1, ha="center", va="bottom")
    return allp


def add_time_bar(fig, x_in, y_in):
    """Segment/time key: four swatches dark -> light (segments in time order) with a 'time' arrow below."""
    fw, fh = fig.get_size_inches()
    sw, shh = 0.12, 0.07
    ax = fig.add_axes([x_in / fw, y_in / fh, 4 * sw / fw, shh / fh])
    for k, c in enumerate(SEGMENTS):
        ax.add_patch(Rectangle((k, 0), 1, 1, color=c, lw=0))
    ax.set_xlim(0, 4); ax.set_ylim(0, 1); ax.axis("off")
    ya = (y_in - 0.065) / fh
    fig.patches.append(FancyArrowPatch((x_in / fw, ya), ((x_in + 4 * sw) / fw, ya), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=5, lw=0.6, color=INK))
    fig.text((x_in + 2 * sw) / fw, (y_in - 0.085) / fh, "time", fontsize=FS, ha="center", va="top", color=INK)


def add_shared_key(fig, ax, xc_in, y0_in, xlim, ylim, length=2.0, sw=0.12, shh=0.07, gap=0.42):
    """Shared scale bar (length 2 v0/omega, same data scale in (c) and (d)) and shared time key (4 swatches dark -> light + arrow),
    side by side, centred at xc_in (inches), on one baseline. y0_in = bottom of the panels (inches)."""
    fw, fh = fig.get_size_inches()
    bb = ax.get_position()
    L = length * bb.width * fw / (xlim[1] - xlim[0])            # scale-bar length in inches (same scale in c and d)
    ybar = y0_in + 0.20 + 0.5 * shh                               # baseline = centre of the swatches
    total = L + gap + 4 * sw
    xs = xc_in - 0.5 * total; xt = xs + L + gap
    tick = 0.045
    kw = dict(transform=fig.transFigure, color=INK, solid_capstyle="butt")
    fig.add_artist(Line2D([xs / fw, (xs + L) / fw], [ybar / fh] * 2, lw=1.2, **kw))
    for xx in (xs, xs + L):
        fig.add_artist(Line2D([xx / fw] * 2, [(ybar - tick) / fh, (ybar + tick) / fh], lw=0.8, **kw))
    fig.text((xs + 0.5 * L) / fw, (y0_in + 0.115) / fh, r"$2\,v_0/\omega$", fontsize=FS, ha="center", va="top", color=INK)
    add_time_bar(fig, xt, y0_in + 0.20)


def add_scale_bar(ax, x0, y0, length=2.0):
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt", zorder=12)
    for xx in (x0, x0 + length):
        ax.plot([xx, xx], [y0 - 0.12, y0 + 0.12], color=INK, lw=0.8, zorder=12)
    ax.text(x0 + 0.5 * length, y0 - 0.2, r"$2\,v_0/\omega$", fontsize=FS, ha="center", va="top", zorder=12)


# ---------------------------------------------------------------- panels (e)-(g)
def correlation(t, Dr, omega, r, uz):
    lam = r + 2 * Dr
    decay = np.exp(-lam * t)
    return (decay * (uz**2 + (1 - uz**2) * np.cos(omega * t)) + r * uz**2 / lam * (1 - decay)
            + r * (1 - uz**2) / (lam**2 + omega**2) * (decay * (-lam * np.cos(omega * t) + omega * np.sin(omega * t)) + lam))


def C_plateau(Dr, omega, r, uz):
    lam = r + 2 * Dr
    return r * uz**2 / lam + r * (1 - uz**2) * lam / (lam**2 + omega**2)


STYLE = {0.2: ("-", "o", 1.25), 1.0: ("-.", "D", 1.25), 2.0: ("--", "s", 1.25), 20.0: ("-", "^", 0.85)}


def style_axes(ax):
    ax.tick_params(direction="in", top=True, right=True, length=2.5, width=0.6, labelsize=FS, pad=2)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def panel_letter(ax, letter):
    ax.text(0.04, 0.965, rf"$\mathrm{{({letter})}}$", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=INK)


def draw_correlations(fig, rects, uzs, letters, data_dir, check, xticks, label_fs=8.5):
    """C_r(t) panels for each u0z in uzs; rects are figure-fraction axes rectangles; one shared legend above them."""
    omegas = [0.2, 2.0, 20.0]
    t = np.linspace(0, 2, 1601)
    for i, (uz, rect, letter) in enumerate(zip(uzs, rects, letters)):
        ax = fig.add_axes(rect)
        for j, w in enumerate(omegas):
            col = OMEGA[w]; ls, mk, lw = STYLE[w]
            if uz < 1.0 or j == 0:   # u0z=1: the three plateau lines coincide -> draw one, neutral grey
                ax.axhline(C_plateau(0.5, w, 1.0, uz), color=col if uz < 1.0 else "#555555", lw=0.6,
                           ls=(0, (3.0, 2.2)), zorder=1, alpha=0.9)
            ax.plot(t, correlation(t, 0.5, w, 1.0, uz), color=col, ls=ls, lw=lw, zorder=2 + 0.1 * j)
            f = data_dir / f"CR_w={w:g}_uz0={uz:g}.json"
            J = json.load(open(f)); p = J["params"]
            assert abs(p["omega"] - w) < 1e-12 and abs(p["uz0"] - uz) < 1e-12 and p["Dr"] == 0.5 and p["r"] == 1.0
            ts, Cs, Es = (np.asarray(J[k]) for k in ("t", "C", "C_err"))
            k0, stride = {0.2: (0, 10), 2.0: (5, 10), 20.0: (2, 8)}[w]     # staggered, sparse markers
            sel = np.arange(k0, len(ts), stride); sel = sel[ts[sel] <= 2.0 + 1e-9]
            ax.plot(ts[sel], Cs[sel], ls="none", marker=mk, ms=2.9, mfc="white", mec=col, mew=0.65, zorder=3 + 0.1 * j)
            late = ts >= 1.6
            check.append((uz, w, C_plateau(0.5, w, 1.0, uz), correlation(50.0, 0.5, w, 1.0, uz),
                          float(np.mean(Cs[late])), float(np.max(np.abs(Cs - np.asarray(J["theory"])))), float(np.max(Es))))
        ax.set(xlim=(-0.04, 2.04), ylim=(-0.8, 1.3), xticks=xticks, yticks=[-0.5, 0, 0.5, 1])
        ax.set_xticklabels([f"{x:g}" for x in xticks])
        style_axes(ax)
        ax.set_xlabel(r"$t$", fontsize=9, labelpad=1)
        if i == 0:
            ax.set_ylabel(r"$C_r(t)$", fontsize=9, labelpad=2)
        else:
            ax.tick_params(labelleft=False)
        panel_letter(ax, letter)
        ax.text(0.96, 0.955, rf"$u_{{0z}}={uz:g}$", transform=ax.transAxes, ha="right", va="top", fontsize=label_fs, color=INK)
    handles = []
    for w in omegas:
        ls, mk, lw = STYLE[w]
        handles.append(Line2D([], [], color=OMEGA[w], ls=ls, lw=lw, marker=mk, ms=3.0, mfc="white", mew=0.65))
    handles.append(Line2D([], [], color="#555555", ls=(0, (3.0, 2.2)), lw=0.7))
    labels = [r"$\omega=0.2$", r"$\omega=2$", r"$\omega=20$", r"steady value $C_r^{\mathrm{st}}$"]
    x0 = rects[0][0]; x1 = rects[-1][0] + rects[-1][2]
    top_y = rects[0][1] + rects[0][3]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5 * (x0 + x1), top_y + 0.012), ncol=4,
               fontsize=FS, frameon=False, handlelength=2.0, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO / "data" / "fig1" / "results_cr")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    ap.add_argument("--png-dpi", type=int, default=200)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    proj = projector(**VIEW)
    segments = langevin(seed=332, T=40.0, dt=0.002, v0=1.0, omega=1.0, D=0.002, Dr=0.012, r=0.10, u0=heading(0.5, 0.0))
    tmp = plt.figure(figsize=(W, 5)); ghost = tmp.add_axes([0, 0, 0.01, 0.01]); ghost.axis("off")
    pc = draw_trajectory(ghost, proj, segments, 0.0); ghost.clear(); ghost.axis("off")
    pp = draw_trajectory(ghost, proj, segments, A_PARTIAL); ghost.clear(); ghost.axis("off")
    lim_a = draw_schematic(ghost, proj); ghost.clear(); ghost.axis("off")
    lim_b = draw_paths(ghost, proj); plt.close(tmp)
    both = np.vstack([pc, pp])
    zlen = both[:, 1].max() * 1.0
    xlim_t = (both[:, 0].min() - 0.75, both[:, 0].max() + 0.55)
    ylim_t = (both[:, 1].min() - 1.75, both[:, 1].max() + 0.95)

    # ---- layout (inches): the four top panels share one height, widths follow their aspect ratios
    aspects = [(l[1] - l[0]) / (m[1] - m[0]) for l, m in ((lim_a[0], lim_a[1]), (lim_b[0], lim_b[1]),
                                                           (xlim_t, ylim_t), (xlim_t, ylim_t))]
    gap = 0.02
    hh = (W - 3 * gap) / sum(aspects)
    widths = [hh * a_ for a_ in aspects]
    bot_axes_h, bot_y = 1.42, 0.43
    legend_gap = 0.30
    top_bottom = bot_y + bot_axes_h + legend_gap + 0.05
    title_h = 0.34
    H = top_bottom + hh + title_h
    fig = plt.figure(figsize=(W, H))
    xs_ = np.cumsum([0.0] + [w_ + gap for w_ in widths])
    slots = {k: (xs_[i], top_bottom, widths[i], hh) for i, k in enumerate("abcd")}
    xb, wb = slots["b"][0], slots["b"][2]
    ax_a = fit_axes(fig, slots["a"], *lim_a); draw_schematic(ax_a, proj)
    ax_b = fit_axes(fig, slots["b"], *lim_b); draw_paths(ax_b, proj)
    ax_c = fit_axes(fig, slots["c"], xlim_t, ylim_t); draw_trajectory(ax_c, proj, segments, 0.0, zlen)
    ax_d = fit_axes(fig, slots["d"], xlim_t, ylim_t); draw_trajectory(ax_d, proj, segments, A_PARTIAL, zlen)
    # ONE shared scale bar + ONE shared time key, centred below the pair (c),(d), on a single baseline
    bc, bd = ax_c.get_position(), ax_d.get_position()
    add_shared_key(fig, ax_c, 0.5 * (bc.x1 + bd.x0) * W, bc.y0 * H, xlim_t, ylim_t)

    # letters (top-left, same height) and titles
    ty = H - 0.03
    for key in "abcd":
        fig.text((slots[key][0] + 0.03) / W, ty / H, rf"$\mathrm{{({key})}}$", fontsize=9.5, ha="left", va="top", color=INK)
    fig.text((xb + 0.5 * wb) / W, ty / H, r"$D=D_r=0$", fontsize=8, ha="center", va="top", color=INK)
    for key, head, note in (("c", r"complete, $a=0$", r"$\mathbf{r}\to\mathbf{0}$"),
                            ("d", r"partial, $a=0.4$", r"$\mathbf{r}\to a\mathbf{r}$")):
        cx = (slots[key][0] + 0.5 * slots[key][2]) / W + 0.01
        fig.text(cx, ty / H, head, fontsize=8, ha="center", va="top", color=INK)
        fig.text(cx, (ty - 0.15) / H, note, fontsize=8.5, ha="center", va="top", color=ORANGE)

    # bottom row
    check = []
    aw, pitch = 1.66, 1.80                 # (e),(f),(g) = C_r(t)
    rects = [[(0.50 + k * pitch) / W, bot_y / H, aw / W, bot_axes_h / H] for k in range(3)]
    draw_correlations(fig, rects, [0.0, 0.5, 1.0], "efg", args.data_dir, check, xticks=[0, 0.5, 1, 1.5, 2])
    name = "fig1"

    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"{name}.pdf", dpi=600, bbox_inches="tight", pad_inches=0.02,
                metadata={"Title": "Figure 1: active particle under torque and stochastic resetting"})
    fig.savefig(args.out / f"{name}.png", dpi=args.png_dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    for c in check:
        print(c)
    print("segments:", len(segments))


if __name__ == "__main__":
    main()
