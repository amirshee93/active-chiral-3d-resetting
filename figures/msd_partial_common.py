"""Helper module for figures/fig2.py and figures/fig3.py: exact steady MSD under complete
and partial resetting (r,u)->(a r,u0) [Eqs. MSD_st, mean_partial, MSD_partial_compact, mean_r0 of the
paper], plotting style helpers, a loader for the collect_partial.py tables, and analytic self-checks.
(Extracted from the draft script make_fig2_partial_sim.py; its stand-alone figure, which used
superseded archived data, has been removed.)
"""
import os, sys
sys.dont_write_bytecode=True
os.environ.setdefault('MPLCONFIGDIR','/tmp/active3d-fig1-mpl')
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FuncFormatter
import numpy as np


def msd_ss(Dr, r, omega, D, v0, uz):
    """Complete resetting, Eq. (MSD_st); identical to make_fig2_final.py."""
    Dr=np.asarray(Dr,dtype=float)
    lam=r+2*Dr
    return 6*D/r + 2*v0**2/(r*(omega**2+lam**2))*(lam+omega**2*(2*Dr+r*uz**2)/(lam*(r+6*Dr)))


def mean_sq_r0(Dr, r, omega, v0, uz):
    """|<r>_{r,0}^st|^2, Eq. (mean_r0)."""
    lam=r+2*np.asarray(Dr,dtype=float)
    return v0**2*(uz**2/lam**2+(1-uz**2)/(lam**2+omega**2))


def msd_partial(Dr, r, omega, D, v0, uz, a):
    """Partial resetting, Eqs. (mean_partial) and (MSD_partial_compact)."""
    a=np.asarray(a,dtype=float)
    return msd_ss(Dr,r,omega,D,v0,uz)/(1-a**2)+2*a/(1+a)*mean_sq_r0(Dr,r,omega,v0,uz)/(1-a)**2


def style_axis(ax):
    ax.tick_params(which='both',direction='in',top=True,right=True,width=0.6)
    ax.tick_params(which='major',length=3)
    ax.tick_params(which='minor',length=1.6)
    ax.set_ylabel(r'$\langle\mathbf{r}^{2}\rangle_r^{\mathrm{st}}$',labelpad=3)
    ax.yaxis.set_minor_formatter(NullFormatter())


def panel_label(ax, k):
    ax.text(0.95,0.94,f'({chr(97+k)})',transform=ax.transAxes,ha='right',va='top',fontsize=9.5,fontweight='bold')


def load_partial(path):
    """Columns: x MSD MSD_err var var_err var*(1-a^2) meansq meansq_err MSD_th var_th meansq_th."""
    data=np.loadtxt(path)
    assert data.ndim==2 and data.shape[1]==11 and np.isfinite(data).all(),path
    assert np.all(data[:,1]>0) and np.all(data[:,2]>=0),path
    return data


def sim_symbols(ax, x, y, err, col, mk, ms=3.5, mew=0.75):
    """Open symbols; vertical error bars only where the bar is larger than the marker.
    Call after the axis limits/scales are final."""
    ax.plot(x,y,ls='none',marker=mk,ms=ms,mfc='white',mec=col,mew=mew,zorder=3)
    fig=ax.figure
    fig.canvas.draw()
    tr=ax.transData
    lo=tr.transform(np.column_stack([x,y-err]))[:,1]
    hi=tr.transform(np.column_stack([x,y+err]))[:,1]
    half_bar=0.5*(hi-lo)                       # display pixels
    half_marker=0.5*ms*fig.dpi/72.
    big=half_bar>half_marker
    if big.any():
        ax.errorbar(x[big],y[big],yerr=err[big],fmt='none',ecolor=col,elinewidth=0.6,capsize=1.2,zorder=2)
    return int(big.sum())


def checks():
    # Sanity values = tikz coordinates of fig:msd_partial in main.tex (u0z=0, D_r=0.01).
    vals={a:float(msd_partial(0.01,1,2.5,1,10,0.,a)) for a in (0.,0.3,0.6,0.9)}
    for a,ref in ((0.,37.15),(0.3,53.75),(0.6,122.3),(0.9,1495.)):
        assert abs(vals[a]/ref-1)<1e-3,(a,vals[a],ref)
    # a=0 reduces to complete resetting.
    d=np.geomspace(.01,100,50)
    for uz in (0.,.5,1.):
        assert np.allclose(msd_partial(d,1,2.5,1,10,uz,0.),msd_ss(d,1,2.5,1,10,uz))
    # Independent check: scaling form Eq. (scaling_partial) at D=0 with F, Lambda.
    r,om,v0=1.3,2.5,10.
    x=d/r; al=om/r
    for uz in (0.,.3,.8):
        F=(al**2*(uz**2+2*x)+(2*x+1)**2*(6*x+1))/((al**2+(2*x+1)**2)*(2*x+1)*(6*x+1))
        L=uz**2/(1+2*x)**2+(1-uz**2)/((1+2*x)**2+al**2)
        for a in (.2,.5,.85):
            k=a/(1-a)
            assert np.allclose(msd_partial(d,r,om,0,v0,uz,a),2*v0**2/(r**2*(1-a**2))*(F+k*L))
    # Variance relation, Eq. (var_partial).
    a=.7; m0=mean_sq_r0(d,1,2.5,10,.4)
    assert np.allclose(msd_partial(d,1,2.5,1,10,.4,a)-m0/(1-a)**2,(msd_ss(d,1,2.5,1,10,.4)-m0)/(1-a**2))
    return vals
