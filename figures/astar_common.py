"""Helper module for figures/fig3.py: boundary a*(u0z, omega/r) of the nonmonotonic regime
under partial resetting at D=0 [Eqs. scaling_partial, F, Lambda, astar of the paper], with analytic checks.
a* = k*/(1+k*), k* = sup_{x>0, F'>0} F'(x)/(-Lambda'(x)), evaluated on a dense log grid
(x = 1e-10..1e3, plus x = 0) with bounded refinement; the supremum is attained as x -> 0+, where it
equals kstar_closed() (checked).  (Extracted from the draft script make_fig3_astar.py.)
"""
import os, sys
sys.dont_write_bytecode=True
os.environ.setdefault('MPLCONFIGDIR','/tmp/active3d-fig1-mpl')
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, MultipleLocator

# ------------------------------------------------------------------ theory
def F(x,al,u):
    p=2*x+1; q=6*x+1
    return (al**2*(u**2+2*x)+p**2*q)/((al**2+p**2)*p*q)

def Lam(x,al,u):
    p=2*x+1
    return u**2/p**2+(1-u**2)/(p**2+al**2)

def dF(x,al,u):
    p=2*x+1; q=6*x+1
    N=al**2*(u**2+2*x)+p**2*q; Np=2*al**2+4*p*q+6*p**2
    Dn=(al**2+p**2)*p*q; Dp=4*p*p*q+(al**2+p**2)*(2*q+6*p)
    return (Np*Dn-N*Dp)/Dn**2

def dLam(x,al,u):
    p=2*x+1
    return -4*u**2/p**3-4*p*(1-u**2)/(p**2+al**2)**2

def kstar_closed(al,u):
    """lim_{x->0+} F'/(-Lambda'); equals k* (checked numerically in checks())."""
    return (al**4*(1-4*u**2)+2*al**2*(1-3*u**2)-1)/(2*(1+u**2*al**2*(al**2+2)))

XG=np.concatenate([[0.0],np.geomspace(1e-10,1e3,40001)])

def kstar_numeric(al,u):
    d=dF(XG,al,u)
    pos=d>0
    if not pos.any(): return 0.0
    g=np.where(pos,d/(-dLam(XG,al,u)),-np.inf)
    i=int(np.argmax(g)); best=g[i]
    if 1<=i<len(XG)-1:   # interior candidate: refine in log x
        lo,hi=np.log(XG[max(i-1,1)]),np.log(XG[i+1])
        h=lambda s:-(dF(np.exp(s),al,u)/(-dLam(np.exp(s),al,u)))
        res=minimize_scalar(h,bounds=(lo,hi),method='bounded',options={'xatol':1e-12})
        best=max(best,-res.fun)
    return float(best)

def astar(al,u):
    k=kstar_numeric(al,u)
    return k/(1+k)

def msd_partial(Dr,r,omega,D,v0,uz,a):
    """Eqs. (MSD_st), (mean_r0), (mean_partial), (MSD_partial_compact); as in make_fig2_partial_sim.py."""
    Dr=np.asarray(Dr,dtype=float); lam=r+2*Dr
    m0=6*D/r+2*v0**2/(r*(omega**2+lam**2))*(lam+omega**2*(2*Dr+r*uz**2)/(lam*(r+6*Dr)))
    q0=v0**2*(uz**2/lam**2+(1-uz**2)/(lam**2+omega**2))
    return m0/(1-a**2)+2*a/(1+a)*q0/(1-a)**2

def G(x,al,u,a):
    k=a/(1-a); return F(x,al,u)+k*Lam(x,al,u)

TIKZ={2.5:"(0.00,0.962) (0.05,0.957) (0.10,0.941) (0.15,0.914) (0.20,0.875) (0.25,0.820) (0.30,0.746) (0.35,0.647) (0.40,0.514) (0.45,0.331) (0.50,0.071) (0.55,0.000) (0.60,0.000) (1.00,0.000)",
      1.0:"(0.00,0.499) (0.05,0.494) (0.10,0.479) (0.15,0.453) (0.20,0.416) (0.25,0.366) (0.30,0.302) (0.35,0.220) (0.40,0.119) (0.45,0.000) (0.50,0.000) (1.00,0.000)",
      10.:"(0.00,1.000) (0.05,0.995) (0.10,0.979) (0.15,0.953) (0.20,0.913) (0.25,0.857) (0.30,0.781) (0.35,0.676) (0.40,0.531) (0.45,0.323) (0.50,0.009) (0.55,0.000) (1.00,0.000)"}

def checks(uu,curves,verbose=True):
    out=[]
    # analytic derivatives vs complex step
    x=np.geomspace(1e-6,1e3,80); h=1e-30
    for al in (1,2.5,10):
        for u in (0,.3,.7,1):
            assert np.allclose(F(x+1j*h,al,u).imag/h,dF(x,al,u),rtol=1e-10,atol=1e-300)
            assert np.allclose(Lam(x+1j*h,al,u).imag/h,dLam(x,al,u),rtol=1e-10,atol=1e-300)
            assert np.all(dLam(x,al,u)<0)
    # scaling form = full formula at D=0
    d=np.geomspace(.01,100,40)
    for uz in (0,.3): 
        for a in (.5,.9):
            assert np.allclose(msd_partial(d,1,2.5,0,10,uz,a)*(1-a**2)/200,G(d,2.5,uz,a))
    # numeric sup vs closed form on the fine grid
    worst=0.
    for al,ast in curves.items():
        kc=np.maximum([kstar_closed(al,u) for u in uu],0); ac=kc/(1+kc)
        worst=max(worst,np.max(abs(ac-ast)))
    out.append(f'max |a*_numeric - a*_closed| over {len(uu)} u0z x {len(curves)} omega/r: {worst:.2e}')
    assert worst<1e-9
    # threshold where a* -> 0 equals the complete-resetting threshold u0z* (F'(0)=0)
    for al in curves:
        uth=np.sqrt(((2*al**2+10)*(al**2+1)/(8*al**2+12)-1)/al**2)
        out.append(f'omega/r={al:g}: a*>0 iff u0z < {uth:.5f};  a*(u0z=0) = {astar(al,0):.6f}')
    # tikz comparison
    for al,s in TIKZ.items():
        bad=[]; mx=0
        for tok in s.split():
            u,v=map(float,tok.strip('()').split(','))
            a=astar(al,u); mx=max(mx,abs(a-v))
            if round(a,3)!=round(v,3): bad.append(f'u0z={u:.2f}: tikz {v:.3f} exact {a:.5f}')
        out.append(f'tikz omega/r={al:g}: max |diff| {mx:.4f}; rounding mismatches: '+('; '.join(bad) if bad else 'none'))
    # just below / above a*: interior maximum of F + k Lambda in x?
    xx=np.geomspace(1e-9,1e4,400001)
    nchk=0
    for al in curves:
        for u in np.linspace(0,0.5,11):
            a0=astar(al,u)
            if a0<=0.002: continue
            e=min(1e-3,(1-a0)/2)
            for da,expect in ((-e,True),(+e,False)):
                y=G(xx,al,u,a0+da); i=int(np.argmax(y))
                assert (0<i<len(xx)-1)==expect,(al,u,a0,da)
                nchk+=1
    out.append(f'interior maximum present at a*-eps and absent at a*+eps (eps=min(1e-3,(1-a*)/2)): {nchk} checks passed')
    if verbose: print('\n'.join(out))
    return out

# ------------------------------------------------------------------ plotting helpers
def style_axis(ax):
    ax.tick_params(which='both',direction='in',top=True,right=True,width=0.6)
    ax.tick_params(which='major',length=3)
    ax.tick_params(which='minor',length=1.6)

def panel_label(ax,k,x=0.95,y=0.94):
    ax.text(x,y,f'({chr(97+k)})',transform=ax.transAxes,ha='right',va='top',fontsize=9.5,fontweight='bold')

def load_partial(path):
    data=np.loadtxt(path)
    assert data.ndim==2 and data.shape[1]==11 and np.isfinite(data).all(),path
    assert np.all(data[:,1]>0) and np.all(data[:,2]>=0),path
    return data

def sim_symbols(ax,x,y,err,col,mk,ms=3.5,mew=0.75):
    ax.plot(x,y,ls='none',marker=mk,ms=ms,mfc='white',mec=col,mew=mew,zorder=3)
    fig=ax.figure; fig.canvas.draw(); tr=ax.transData
    lo=tr.transform(np.column_stack([x,y-err]))[:,1]; hi=tr.transform(np.column_stack([x,y+err]))[:,1]
    big=0.5*(hi-lo)>0.5*ms*fig.dpi/72.
    if big.any():
        ax.errorbar(x[big],y[big],yerr=err[big],fmt='none',ecolor=col,elinewidth=0.6,capsize=1.2,zorder=2)
    return int(big.sum())

R,OMEGA,V0=1.0,2.5,10.0
CASES=[(0.3,0.5,'#0072B2','o','-'),(0.3,0.9,'#D55E00','s','--'),(0.0,0.9,'#009E73','^','-.')]
