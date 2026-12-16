#!/usr/bin/env python
"""Theory grids for Fig. 4 (complete resetting, a=0; r=1, omega=2.5, D=1, v0=10) from the moment hierarchy theory/hier.py.
Keys: dr, u (axes of (a),(b)); Ka [u0z=0,0.5,1 x dr]; Kb [D_r=0.01,0.5,2 x u]; mdr, mu, map (K^st map of (c));
ru, kr, kexc (K^st ridge: location of the maximum over D_r and its excess over the D_r->0 value);
mru, mr (MSD ridge).
Usage (repo root):  python theory/fig4_theory.py   ->  data/theory/fig4_theory.npz   (about a minute)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
from hier import numeric_solver
solve,_=numeric_solver(4); R,D,W,V=1.,1.,2.5,10.
Kf=lambda dr,u: solve(V,D,dr,W,R,0.,u)['K']
def msd(dr,u):
    lam=R+2*dr; S=(2*dr+R*u*u)/(R+6*dr)
    return 6*D/R+2*V**2/R*(S/lam+(1-S)*lam/(lam**2+W**2))
U3=[0,0.5,1]; DR3=[0.01,0.5,2]
if __name__ == '__main__':
    g={}; g['dr']=np.logspace(-4,2,200); g['u']=np.linspace(0,1,200)
    g['Ka']=np.array([[Kf(d,u) for d in g['dr']] for u in U3])
    g['Kb']=np.array([[Kf(d,u) for u in g['u']] for d in DR3])
    g['mdr']=np.logspace(-4,2,120); g['mu']=np.linspace(0,1,80)
    g['map']=np.array([[Kf(d,u) for d in g['mdr']] for u in g['mu']])
    # ridges
    ru=np.unique(np.concatenate([np.linspace(0,0.78,40),np.linspace(0.78,0.8195,80)])); kr=[];ke=[]
    for u in ru:
        res=minimize_scalar(lambda l:-Kf(10**l,u),bounds=(-8,1),method='bounded',options={'xatol':1e-7})
        kr.append(10**res.x); ke.append(-res.fun-Kf(1e-9,u))
    g['ru']=ru; g['kr']=np.array(kr); g['kexc']=np.array(ke)
    mu_=np.unique(np.concatenate([np.linspace(0,0.49,40),np.linspace(0.49,0.51085,80)])); mr=[]
    for u in mu_:
        res=minimize_scalar(lambda l:-msd(10**l,u),bounds=(-9,2),method='bounded',options={'xatol':1e-6}); mr.append(10**res.x)
    g['mru']=mu_; g['mr']=np.array(mr)
    out = sys.argv[1] if len(sys.argv) > 1 else REPO/'data'/'theory'/'fig4_theory.npz'
    np.savez(out,**g); print('wrote', out)
