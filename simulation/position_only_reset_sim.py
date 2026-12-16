"""Langevin simulation of position-only partial resetting (r,u) -> (a r,u) for the 3D chiral ABP (Fig. 3(e)).
Integrator identical to simulation/partial_reset_sim.py (exact torque rotation about z,
geodesic projected rotational-noise step, trapezoidal position update, reset prob 1-exp(-r dt)),
except: the orientation is NOT reset, and initial orientations are isotropic.
Particles start at r=0; burn-in t_eq, then time average of r^2 over t_meas (sampled every 10 steps).
Errors: standard error over G independent replicate groups of particles.
Usage (repo root):
  python simulation/position_only_reset_sim.py 2000 200      # N particles, t_meas: all (a, D_r) points
  python simulation/position_only_reset_sim.py --topup        # N=8000, t_meas=300 rerun of the points with D_r <= 4.7
The manuscript data (data/fig3/position_only_reset.json) are the first run followed by the top-up."""
import math, json, sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange

def theory_noorient(Dr, a, r, omega, D, v0):
    g = 2*Dr + r*(1-a)
    return (6*D + 2*v0**2/3*(1/g + 2*g/(g**2+omega**2)))/(r*(1-a**2))

def theory_orient(Dr, a, uz, r, omega, D, v0):  # paper eq:MSD_partial_compact
    lam = r + 2*Dr
    m0 = 6*D/r + 2*v0**2/(r*(omega**2+lam**2))*(lam + omega**2*(2*Dr+r*uz**2)/(lam*(r+6*Dr)))
    q0 = v0**2*(uz**2/lam**2 + (1-uz**2)/(lam**2+omega**2))
    return m0/(1-a**2) + 2*a/(1+a)*q0/(1-a)**2

@njit(parallel=True, cache=True)
def run(N, Dr, a, r, omega, D, v0, dt, n_eq, n_meas, every, seed):
    out = np.zeros(N)
    c = math.cos(omega*dt); s = math.sin(omega*dt)
    srot = math.sqrt(2.0*Dr*dt); stra = math.sqrt(2.0*D*dt)
    preset = 1.0 - math.exp(-r*dt)
    for i in prange(N):
        np.random.seed(seed + i)
        # isotropic initial orientation
        ux = np.random.standard_normal(); uy = np.random.standard_normal(); uz = np.random.standard_normal()
        nn = 1.0/math.sqrt(ux*ux+uy*uy+uz*uz); ux*=nn; uy*=nn; uz*=nn
        x = 0.0; y = 0.0; z = 0.0
        sr2 = 0.0; cnt = 0.0
        for step in range(n_eq + n_meas):
            ox = ux; oy = uy; oz = uz
            tx = c*ux - s*uy; uy = s*ux + c*uy; ux = tx
            ex = np.random.standard_normal(); ey = np.random.standard_normal(); ez = np.random.standard_normal()
            pr = ex*ux + ey*uy + ez*uz
            ex = srot*(ex-pr*ux); ey = srot*(ey-pr*uy); ez = srot*(ez-pr*uz)
            m = math.sqrt(ex*ex+ey*ey+ez*ez)
            if m > 0.0:
                cm = math.cos(m); sm = math.sin(m)/m
                ux = ux*cm + ex*sm; uy = uy*cm + ey*sm; uz = uz*cm + ez*sm
                nn = 1.0/math.sqrt(ux*ux+uy*uy+uz*uz); ux*=nn; uy*=nn; uz*=nn
            hv = 0.5*v0*dt
            x += hv*(ox+ux) + stra*np.random.standard_normal()
            y += hv*(oy+uy) + stra*np.random.standard_normal()
            z += hv*(oz+uz) + stra*np.random.standard_normal()
            if np.random.random() < preset:
                x *= a; y *= a; z *= a          # position only; u untouched
            if step >= n_eq and (step-n_eq) % every == 0:
                sr2 += x*x+y*y+z*z; cnt += 1.0
        out[i] = sr2/cnt
    return out

OUT = Path(__file__).resolve().parents[1] / 'data' / 'fig3' / 'position_only_reset.json'


def first_run(N, tmeas):
    r, omega, D, v0 = 1.0, 2.5, 1.0, 10.0
    G = 20
    Drs = np.logspace(-2, 2, 10)
    res = []
    for a in (0.0, 0.5, 0.9):
        for k, Dr in enumerate(Drs):
            dt = min(1e-3, 0.004/Dr)
            teq = max(15.0/(r*(1-a**2)), 15.0/(2*Dr + r*(1-a)), 20.0)
            n_eq, n_meas = int(teq/dt), int(tmeas/dt)
            every = max(1, int(0.01/dt))
            t0 = time.time()
            v = run(N, Dr, a, r, omega, D, v0, dt, n_eq, n_meas, every, 1000003*k + int(a*1e6) + 7)
            grp = v.reshape(G, -1).mean(1)
            m, e = grp.mean(), grp.std(ddof=1)/math.sqrt(G)
            th = theory_noorient(Dr, a, r, omega, D, v0)
            res.append(dict(a=a, Dr=Dr, dt=dt, teq=teq, sim=m, err=e, theory=th,
                            reldev=(m-th)/th, relerr=e/th,
                            orient_u0z0=theory_orient(Dr, a, 0.0, r, omega, D, v0)))
            print(f"a={a} Dr={Dr:.4g} sim={m:.5g}+-{e:.2g} th={th:.5g} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(params=dict(r=r, omega=omega, D=D, v0=v0, N=N, groups=G, tmeas=tmeas), results=res),
              open(OUT, 'w'), indent=1)


def topup():
    """Higher-statistics rerun (N=8000, t_meas=300, new seeds) for D_r <= 4.7, where the frozen heading
    makes particle-to-particle fluctuations large; replaces those points in OUT."""
    d = json.load(open(OUT)); p = d['params']; r, omega, D, v0 = p['r'], p['omega'], p['D'], p['v0']
    N, G, tmeas = 8000, 20, 300.0
    for q in d['results']:
        if q['Dr'] > 4.7: continue
        a, Dr = q['a'], q['Dr']; dt = q['dt']; teq = q['teq']
        v = run(N, Dr, a, r, omega, D, v0, dt, int(teq/dt), int(tmeas/dt), max(1, int(0.01/dt)),
                int(Dr*1e7) + int(a*1e5) + 555555555)
        grp = v.reshape(G, -1).mean(1); m = grp.mean(); e = grp.std(ddof=1)/math.sqrt(G); th = q['theory']
        q.update(sim=m, err=e, reldev=(m-th)/th, relerr=e/th, N=N, tmeas=tmeas)
        print(f"a={a} Dr={Dr:.4g} sim={m:.5g}+-{e:.2g} th={th:.5g}", flush=True)
    d['note'] = 'Dr<=4.64: N=8000, tmeas=300; Dr>4.7: N=2000, tmeas=200; G=20 replicate groups'
    json.dump(d, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1:] == ['--topup']:
        topup()
    else:
        first_run(int(sys.argv[1]), float(sys.argv[2]))
