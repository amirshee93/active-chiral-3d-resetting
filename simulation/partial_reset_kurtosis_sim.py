#!/usr/bin/env python
"""Langevin simulation of a 3D active Brownian particle with constant torque
omega*z_hat, under Poissonian *partial* resetting (r, u) -> (a r, u0) at rate r,
extended to record the steady fourth moment <r^4> and the excess kurtosis
in the JCP definition (Pattanayak, Shee, Chaudhuri & Chaudhuri, J. Chem. Phys.
163, 244902, 2025),
    Kst = <r^4> / mu4 - 1,
    mu4 = <r^2>^2 + 2 sum_ij <ri rj>^2 - 2 |<r>|^4
(equivalently mu4 from the mean m and the covariance C). mu4 is <|r|^4> of the
Gaussian with the same mean and covariance, so Kst = 0 for every Gaussian.
The retired raw normalization <r^4>/<r^2>^2 - 5/3 is not computed: it is not the
paper quantity, and partial resetting does not drive it to the Gaussian value.
Copy of simulation/partial_reset_sim.py (validated for Figs. 2, 3);
the dynamics and integrator are unchanged, except that the noise draws are skipped
when D = 0 (translational) or D_r = 0 (rotational), which only changes the RNG stream.

Equations (Ito):
  dr = v0 u dt + sqrt(2D) dB
  du = (omega z_hat x u) dt - 2 Dr u dt + sqrt(2 Dr) (I - u u) . dW
Integrator (Cartesian, no polar singularity):
  * torque: exact rotation of u about z by omega*dt
  * rotational noise: geodesic step of the projected Gaussian, renormalised
  * position: r += v0 dt (u_old + u_new)/2 + sqrt(2 D dt) xi'
  * reset: with probability 1 - exp(-r dt) per step, r <- a r, u <- u0
u0 = (sqrt(1 - u0z^2), 0, u0z).  All particles start at r = 0, u = u0.
Steady-state observables: time average (after t_eq) of ensemble averages over N
independent particles, sampled every `sample_dt`.  Particles are split into G groups
(particle i -> group i mod G).  Errors: standard error over groups for linear
observables; for Kst (a ratio of moments) the jackknife over groups. Each group
stores the mean, the full second-moment tensor and <r^4>, which is what mu4 needs.

Closed-form limits:
  v0 = 0:            <r^2> = 6D/[r(1-a^2)], <r^4> = 120 D^2/[r^2 (1-a^2)^2 (1+a^2)],
                     Kst = (1-a^2)/(1+a^2)                        -> 0 as a -> 1
  D = Dr = omega = 0: <r^2> = 2 v0^2/[r^2 (1-a)(1-a^2)],
                     <r^4> = 24 v0^4/[r^4 (1-a)(1-a^2)(1-a^3)(1-a^4)],
                     Kst = (1-a)^2 (1+a) (7+4a+4a^2+a^3)
                           / [(1+a^2)(1+a+a^2)(5-2a-a^2)]         -> 0 as a -> 1
                     with mu4 = 3<r^2>^2 - 2|<r>|^4 in this limit.
Both limits equal 1 and 7/5 at a = 0. Kst stays non-negative.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from numba import njit

# group_acc columns: sums over the samples in one group (not means).
# x, y, z, xx, yy, zz, xy, xz, yz, uz, uz2, u.u0, count, r4
C_X, C_Y, C_Z = 0, 1, 2
C_XX, C_YY, C_ZZ, C_XY, C_XZ, C_YZ = 3, 4, 5, 6, 7, 8
C_UZ, C_UZ2, C_UU0, C_CNT, C_R4 = 9, 10, 11, 12, 13
N_ACC = 14


def kst_passive(a):
    """v0 = 0. Equals 1 at a = 0."""
    return (1.0 - a * a) / (1.0 + a * a)


def kst_ballistic(a):
    """D = Dr = omega = 0. Equals 7/5 at a = 0."""
    return ((1.0 - a) ** 2 * (1.0 + a) * (a ** 3 + 4.0 * a * a + 4.0 * a + 7.0)
            / ((1.0 + a * a) * (1.0 + a + a * a) * (5.0 - 2.0 * a - a * a)))


def kst_from_sums(sx, sy, sz, sxx, syy, szz, sxy, sxz, syz, sr4, cnt):
    """Kst from un-normalized sums. mu4 = <r^2>^2 + 2 sum_ij <ri rj>^2 - 2|<r>|^4."""
    cnt = float(cnt)
    m = np.array([sx, sy, sz], dtype=float) / cnt
    S = np.array([[sxx, sxy, sxz],
                  [sxy, syy, syz],
                  [sxz, syz, szz]], dtype=float) / cnt
    r2 = float(S[0, 0] + S[1, 1] + S[2, 2])
    r4 = float(sr4) / cnt
    mm = float(m @ m)
    mu4 = r2 * r2 + 2.0 * float(np.sum(S * S)) - 2.0 * mm * mm
    return r4 / mu4 - 1.0, mu4, r2, r4, m


def kst_of_total(tot):
    return kst_from_sums(tot[C_X], tot[C_Y], tot[C_Z], tot[C_XX], tot[C_YY], tot[C_ZZ],
                         tot[C_XY], tot[C_XZ], tot[C_YZ], tot[C_R4], tot[C_CNT])


# ----------------------------------------------------------------- theory
def msd_complete(Dr, r, omega, D, v0, uz):
    lam = r + 2 * Dr
    return 6 * D / r + 2 * v0**2 / (r * (omega**2 + lam**2)) * (
        lam + omega**2 * (2 * Dr + r * uz**2) / (lam * (r + 6 * Dr)))


def mean_sq_complete(Dr, r, omega, v0, uz):
    lam = r + 2 * Dr
    return v0**2 * (uz**2 / lam**2 + (1 - uz**2) / (lam**2 + omega**2))


def theory(Dr, a, uz, r, omega, D, v0):
    m0 = msd_complete(Dr, r, omega, D, v0, uz)
    q0 = mean_sq_complete(Dr, r, omega, v0, uz)
    lam = r + 2 * Dr
    msd = m0 / (1 - a**2) + 2 * a / (1 + a) * q0 / (1 - a) ** 2
    meansq = q0 / (1 - a) ** 2
    var = (m0 - q0) / (1 - a**2)
    C = r / lam * uz**2 + r * lam / (lam**2 + omega**2) * (1 - uz**2)
    uz_mean = r * uz / lam
    uz2 = (2 * Dr + r * uz**2) / (r + 6 * Dr)
    th = dict(msd=msd, meansq=meansq, var=var, msd0=m0, meansq0=q0,
              var0=m0 - q0, C_uu0=C, uz_mean=uz_mean, uz2_mean=uz2,
              r4=None, mu4=None, Kst=None, K=None, limit=None)
    if v0 == 0.0:
        th['r4'] = 120 * D**2 / (r**2 * (1 - a**2) ** 2 * (1 + a**2))
        th['mu4'] = (5.0 / 3.0) * msd**2          # <|r|^4> of the isotropic Gaussian with this <r^2>
        th['limit'] = 'passive'
        closed = kst_passive(a)
    elif D == 0.0 and Dr == 0.0 and omega == 0.0:
        th['r4'] = 24 * v0**4 / (r**4 * (1 - a) * (1 - a**2) * (1 - a**3) * (1 - a**4))
        th['mu4'] = 3.0 * msd**2 - 2.0 * meansq**2   # mu4 = 3<s^2>^2 - 2<s>^4 along the run
        th['limit'] = 'ballistic'
        closed = kst_ballistic(a)
    else:
        closed = None
    if th['r4'] is not None:
        th['Kst'] = th['r4'] / th['mu4'] - 1.0
        th['K'] = th['Kst']
        assert abs(th['Kst'] - closed) < 1e-8
    return th


# ----------------------------------------------------------------- kernel
@njit(cache=True)
def _run(N, G, Dr, a, u0x, u0z, r, omega, D, v0, dt, n_eq, n_meas, every, rng):
    # acc columns: x, y, z, xx, yy, zz, xy, xz, yz, uz, uz2, u.u0, count, r4
    acc = np.zeros((G, 14))
    c = math.cos(omega * dt)
    s = math.sin(omega * dt)
    srot = math.sqrt(2.0 * Dr * dt)
    stra = math.sqrt(2.0 * D * dt)
    preset = 1.0 - math.exp(-r * dt)
    n_tot = n_eq + n_meas
    hv = 0.5 * v0 * dt
    for i in range(N):
        g = i % G
        x = 0.0
        y = 0.0
        z = 0.0
        ux = u0x
        uy = 0.0
        uz = u0z
        sx = 0.0; sy = 0.0; sz = 0.0
        sxx = 0.0; syy = 0.0; szz = 0.0; sxy = 0.0; sxz = 0.0; syz = 0.0
        sr4 = 0.0
        suz = 0.0; suz2 = 0.0; suu0 = 0.0; cnt = 0.0
        for step in range(n_tot):
            ox = ux; oy = uy; oz = uz
            # torque about z (exact rotation)
            tx = c * ux - s * uy
            uy = s * ux + c * uy
            ux = tx
            # rotational diffusion: projected Gaussian, geodesic step
            if srot > 0.0:
                ex = rng.standard_normal()
                ey = rng.standard_normal()
                ez = rng.standard_normal()
                pr = ex * ux + ey * uy + ez * uz
                ex = srot * (ex - pr * ux)
                ey = srot * (ey - pr * uy)
                ez = srot * (ez - pr * uz)
                m = math.sqrt(ex * ex + ey * ey + ez * ez)
                if m > 0.0:
                    cm = math.cos(m)
                    sm = math.sin(m) / m
                    ux = ux * cm + ex * sm
                    uy = uy * cm + ey * sm
                    uz = uz * cm + ez * sm
                    nn = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz)
                    ux *= nn; uy *= nn; uz *= nn
            # position
            x += hv * (ox + ux)
            y += hv * (oy + uy)
            z += hv * (oz + uz)
            if stra > 0.0:
                x += stra * rng.standard_normal()
                y += stra * rng.standard_normal()
                z += stra * rng.standard_normal()
            # Poissonian partial reset
            if rng.random() < preset:
                x *= a; y *= a; z *= a
                ux = u0x; uy = 0.0; uz = u0z
            # sample
            if step >= n_eq and (step - n_eq) % every == 0:
                q = x * x + y * y + z * z
                sx += x; sy += y; sz += z
                sxx += x * x; syy += y * y; szz += z * z
                sxy += x * y; sxz += x * z; syz += y * z
                sr4 += q * q
                suz += uz; suz2 += uz * uz
                suu0 += ux * u0x + uz * u0z
                cnt += 1.0
        acc[g, 0] += sx; acc[g, 1] += sy; acc[g, 2] += sz
        acc[g, 3] += sxx; acc[g, 4] += syy; acc[g, 5] += szz
        acc[g, 6] += sxy; acc[g, 7] += sxz; acc[g, 8] += syz
        acc[g, 9] += suz; acc[g, 10] += suz2; acc[g, 11] += suu0
        acc[g, 12] += cnt; acc[g, 13] += sr4
    return acc


def default_dt(Dr, r, omega):
    return min(1e-3, 0.02 / max(Dr, 1e-12), 0.0025 / max(omega, 1e-12), 0.001 / r)


def default_teq(Dr, a, r):
    # slowest relaxation: mean position, rate r(1-a) (r^2: r(1-a^2), r^4: r(1-a^4))
    lam = r + 2 * Dr
    return max(15.0 / (r * (1 - a)), 12.0 / lam, 20.0)


def kurt_stats(acc):
    """Pooled Kst, jackknife SE over groups, and per-group mean/SE."""
    if acc.shape[1] != N_ACC:
        raise ValueError(f'group_acc has {acc.shape[1]} columns; Kst needs the {N_ACC}-column '
                         'second-moment layout (re-run partial_reset_kurtosis_sim.py)')
    G = acc.shape[0]
    tot = acc.sum(axis=0)
    Kpool = float(kst_of_total(tot)[0])
    Kjk = np.empty(G)
    for g in range(G):
        Kjk[g] = kst_of_total(tot - acc[g])[0]
    jk_se = float(math.sqrt((G - 1) / G * np.sum((Kjk - Kjk.mean()) ** 2)))
    Kg = np.array([kst_of_total(acc[g])[0] for g in range(G)])
    return Kpool, jk_se, float(Kg.mean()), float(np.std(Kg, ddof=1) / math.sqrt(G)), Kg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--Dr', type=float, required=True)
    p.add_argument('--a', type=float, required=True)
    p.add_argument('--uz0', type=float, required=True)
    p.add_argument('--r', type=float, default=1.0)
    p.add_argument('--omega', type=float, default=2.5)
    p.add_argument('--D', type=float, default=1.0)
    p.add_argument('--v0', type=float, default=10.0)
    p.add_argument('--N', type=int, default=20000, help='independent particles')
    p.add_argument('--groups', type=int, default=40)
    p.add_argument('--dt', type=float, default=0.0, help='0 -> automatic')
    p.add_argument('--teq', type=float, default=0.0, help='0 -> automatic')
    p.add_argument('--tmeas', type=float, default=200.0)
    p.add_argument('--sample-dt', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--out', required=True)
    A = p.parse_args()

    dt = A.dt if A.dt > 0 else default_dt(A.Dr, A.r, A.omega)
    teq = A.teq if A.teq > 0 else default_teq(A.Dr, A.a, A.r)
    n_eq = int(round(teq / dt))
    n_meas = int(round(A.tmeas / dt))
    every = max(1, int(round(A.sample_dt / dt)))
    u0z = A.uz0
    u0x = math.sqrt(max(0.0, 1.0 - u0z**2))

    t0 = time.time()
    acc = _run(A.N, A.groups, A.Dr, A.a, u0x, u0z, A.r, A.omega, A.D, A.v0,
               dt, n_eq, n_meas, every, np.random.default_rng(A.seed))
    wall = time.time() - t0

    cnt = acc[:, C_CNT]
    mean_g = acc[:, C_X:C_Z + 1] / cnt[:, None]
    msd_g = (acc[:, C_XX] + acc[:, C_YY] + acc[:, C_ZZ]) / cnt
    r4_g = acc[:, C_R4] / cnt
    msq_g = (mean_g**2).sum(axis=1)
    var_g = msd_g - msq_g
    G = A.groups
    se = lambda v: float(np.std(v, ddof=1) / math.sqrt(G))
    tot = acc.sum(axis=0)
    Kpool, _mu4, msd, r4, mean = kst_of_total(tot)
    msq = float((mean**2).sum())
    Kpool, Kse, Kgm, Kgse, Kg = kurt_stats(acc)
    th = theory(A.Dr, A.a, u0z, A.r, A.omega, A.D, A.v0)
    res = dict(
        params=dict(Dr=A.Dr, a=A.a, uz0=u0z, r=A.r, omega=A.omega, D=A.D, v0=A.v0,
                    N=A.N, groups=G, dt=dt, teq=teq, tmeas=A.tmeas,
                    sample_dt=every * dt, seed=A.seed),
        msd=float(msd), msd_err=se(msd_g),
        r4=float(r4), r4_err=se(r4_g),
        mu4=float(_mu4),
        Kst=Kpool, K=Kpool, Kst_err=Kse, K_err=Kse, K_groupmean=Kgm, K_groupmean_err=Kgse,
        mean=[float(v) for v in mean], mean_err=[se(mean_g[:, k]) for k in range(3)],
        meansq=msq, meansq_err=se(msq_g),
        var=float(msd - msq), var_err=se(var_g),
        uz_mean=float(tot[C_UZ] / tot[C_CNT]), uz_mean_err=se(acc[:, C_UZ] / cnt),
        uz2_mean=float(tot[C_UZ2] / tot[C_CNT]), uz2_mean_err=se(acc[:, C_UZ2] / cnt),
        C_uu0=float(tot[C_UU0] / tot[C_CNT]), C_uu0_err=se(acc[:, C_UU0] / cnt),
        group_acc=acc.tolist(),
        theory=th, wall_s=wall)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    with open(A.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(A.out + '.tmp', A.out)
    print(f"Dr={A.Dr:g} a={A.a:g} uz0={u0z:g} r={A.r:g} omega={A.omega:g} D={A.D:g} v0={A.v0:g} "
          f"dt={dt:g} teq={teq:g} tmeas={A.tmeas:g} N={A.N} G={G}")
    for k in ('msd', 'r4', 'Kst', 'meansq', 'var'):
        e = res.get(k + '_err', float('nan')); t = th.get(k)
        if t is None:
            print(f"  {k:6s} sim={res[k]:.6g} +- {e:.2g}")
        else:
            print(f"  {k:6s} sim={res[k]:.6g} +- {e:.2g}  theory={t:.6g}  "
                  f"diff={res[k]-t:+.3g} ({(res[k]-t)/e if e > 0 else float('nan'):+.1f} sigma)")
    print(f"  K group-mean={Kgm:.5f} +- {Kgse:.2g}")
    print(f"  wall={wall:.1f}s  steps/s={A.N*(n_eq+n_meas)/wall:.3g}")


if __name__ == '__main__':
    main()
