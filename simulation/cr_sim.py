#!/usr/bin/env python
"""Langevin simulation of the orientation autocorrelation C_r(t) = <u(t).u0> of a 3D
active particle under constant torque omega*z_hat and Poissonian complete resetting
of the orientation, u -> u0, at rate r (position is irrelevant for C_r).
Paper: active_torque_3d_resetting, Sec. Orientation autocorrelation, Fig. 1(e)-(g).
Integrator: identical to partial_reset_sim.py (Cartesian, no polar singularity):
  * torque: exact rotation of u about z by omega*dt
  * rotational noise: eta = sqrt(2 Dr dt) (I - u u) xi, geodesic step, renormalised
  * reset: with probability 1 - exp(-r dt) per step, u <- u0
u0 = (sqrt(1-u0z^2), 0, u0z); every particle starts at u = u0 at t = 0.
C_r(t) is sampled every sample_dt on [0, T]; particles are split into G groups and
the error is the standard error over groups.  Output: JSON with t, C, C_err, theory.
"""
import argparse, json, math, os, time
import numpy as np
from numba import njit

def C_theory(t, Dr, omega, r, u0z):          # Eq. (Cor_reset_full)
    lam = r + 2 * Dr
    e = np.exp(-lam * t)
    return (e * (u0z**2 + (1 - u0z**2) * np.cos(omega * t))
            + r * u0z**2 / lam * (1 - e)
            + r * (1 - u0z**2) * (e * (-lam * np.cos(omega * t) + omega * np.sin(omega * t)) + lam)
            / (lam**2 + omega**2))

@njit(cache=True)
def _run(N, G, Dr, u0x, u0z, r, omega, dt, n_steps, every, rng):
    ns = n_steps // every + 1
    acc = np.zeros((G, ns))
    cnt = np.zeros(G)
    c = math.cos(omega * dt); s = math.sin(omega * dt)
    srot = math.sqrt(2.0 * Dr * dt)
    preset = 1.0 - math.exp(-r * dt)
    for i in range(N):
        g = i % G
        ux = u0x; uy = 0.0; uz = u0z
        acc[g, 0] += 1.0
        cnt[g] += 1.0
        for step in range(1, n_steps + 1):
            tx = c * ux - s * uy
            uy = s * ux + c * uy
            ux = tx
            if srot > 0.0:
                ex = rng.standard_normal(); ey = rng.standard_normal(); ez = rng.standard_normal()
                pr = ex * ux + ey * uy + ez * uz
                ex = srot * (ex - pr * ux); ey = srot * (ey - pr * uy); ez = srot * (ez - pr * uz)
                m = math.sqrt(ex * ex + ey * ey + ez * ez)
                if m > 0.0:
                    cm = math.cos(m); sm = math.sin(m) / m
                    ux = ux * cm + ex * sm; uy = uy * cm + ey * sm; uz = uz * cm + ez * sm
                    nn = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz)
                    ux *= nn; uy *= nn; uz *= nn
            if rng.random() < preset:
                ux = u0x; uy = 0.0; uz = u0z
            if step % every == 0:
                acc[g, step // every] += ux * u0x + uz * u0z
    return acc, cnt

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--Dr', type=float, default=0.5)
    p.add_argument('--omega', type=float, required=True)
    p.add_argument('--uz0', type=float, required=True)
    p.add_argument('--r', type=float, default=1.0)
    p.add_argument('--N', type=int, default=100000)
    p.add_argument('--groups', type=int, default=20)
    p.add_argument('--dt', type=float, default=5e-4)
    p.add_argument('--T', type=float, default=2.0)
    p.add_argument('--sample-dt', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--out', required=True)
    A = p.parse_args()
    n_steps = int(round(A.T / A.dt)); every = max(1, int(round(A.sample_dt / A.dt)))
    u0x = math.sqrt(max(0.0, 1 - A.uz0**2))
    t0 = time.time()
    acc, cnt = _run(A.N, A.groups, A.Dr, u0x, A.uz0, A.r, A.omega, A.dt, n_steps, every,
                    np.random.default_rng(A.seed))
    wall = time.time() - t0
    t = np.arange(acc.shape[1]) * every * A.dt
    Cg = acc / cnt[:, None]
    C = acc.sum(0) / cnt.sum()
    Ce = Cg.std(0, ddof=1) / math.sqrt(A.groups)
    th = C_theory(t, A.Dr, A.omega, A.r, A.uz0)
    res = dict(params=dict(Dr=A.Dr, omega=A.omega, uz0=A.uz0, r=A.r, N=A.N, groups=A.groups, dt=A.dt,
                           T=A.T, sample_dt=every * A.dt, seed=A.seed),
               t=t.tolist(), C=C.tolist(), C_err=Ce.tolist(), C_groups=Cg.tolist(), theory=th.tolist(), wall_s=wall)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    with open(A.out + '.tmp', 'w') as f: json.dump(res, f)
    os.replace(A.out + '.tmp', A.out)
    z = (C[1:] - th[1:]) / np.where(Ce[1:] > 0, Ce[1:], np.inf)
    print(f"omega={A.omega:g} uz0={A.uz0:g} N={A.N} dt={A.dt:g}: max|C-th|={np.abs(C-th).max():.2e} "
          f"max|z|={np.abs(z).max():.2f} chi2/n={np.mean(z**2):.2f} C(T)={C[-1]:.5f} th(T)={th[-1]:.5f} wall={wall:.1f}s")

if __name__ == '__main__':
    main()
