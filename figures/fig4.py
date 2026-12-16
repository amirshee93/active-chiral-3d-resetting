"""Fig. 4 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting'.
Steady-state kurtosis K^st under complete resetting (a=0), r=1, omega=2.5, D=1, v0=10.
(a) K^st vs D_r for u0z=0, 0.5, 1; (b) K^st vs u0z for D_r=0.01, 0.5, 2 (moment-hierarchy lines, Langevin symbols);
(c) map of K^st(D_r, u0z) with the K^st=1 contour, the K^st ridge (dashed) and the MSD ridge (dotted);
right-axis ticks mark u0z^star (MSD threshold) and u0z^K (kurtosis threshold).
Data: data/theory/fig4_theory.npz (theory/fig4_theory.py), data/kurtosis/K_vs_*_uz0=*.dat and K_vs_uz0_Dr=*.dat
(Langevin, K^st columns; analysis/convert_kurtosis.py). u0z^K is located live with theory/hier.py.
Usage (repo root): python figures/fig4.py   ->  figures/output/fig4.{pdf,png}
"""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
from hier import numeric_solver
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.optimize import minimize_scalar, brentq
solve,_=numeric_solver(4); R,D,W,V=1.,1.,2.5,10.
Kf=lambda dr,u: solve(V,D,dr,W,R,0.,u)['K']
def msd(dr,u):
    lam=R+2*dr; S=(2*dr+R*u*u)/(R+6*dr)
    return 6*D/R+2*V**2/R*(S/lam+(1-S)*lam/(lam**2+W**2))
U3=[0,0.5,1]; DR3=[0.01,0.5,2]
g=dict(np.load(REPO/'data'/'theory'/'fig4_theory.npz'))
OUT=REPO/'figures'/'output'; OUT.mkdir(exist_ok=True)
a=W/R; ustar=np.sqrt(((a*a+1)**2-2)/(2*a*a*(2*a*a+3)))
ke=g['kexc']; i=np.where(ke<=1e-4)[0][0]
uK=brentq(lambda u: -minimize_scalar(lambda l:-Kf(10**l,u),bounds=(-4,1),method='bounded',options={'xatol':1e-6}).fun-Kf(1e-7,u)-1e-6, g['ru'][i-1],g['ru'][i]+0.02) if i>0 else np.nan
okK=g['ru']<uK; okM=g['mru']<ustar
# Langevin K^st (columns: x Kst Kst_err Kst_th ...; analysis/convert_kurtosis.py)
KD=REPO/'data'/'kurtosis'
load=lambda fn: np.loadtxt(KD/fn)[:,:4]
simA=[load(f'K_vs_Dr_a=0_uz0={u:g}.dat') for u in U3]
simB=[load(f'K_vs_uz0_Dr={d:g}.dat') for d in DR3]
C=['#0072B2','#009E73','#D55E00']; LS=['-','--',':']; MK=['o','s','^']
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6,
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.minor.width':0.6,'ytick.minor.width':0.6,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.minor.size':1.6,'ytick.minor.size':1.6})
fig,ax=plt.subplots(1,3,figsize=(7.05,2.45),constrained_layout=True)
for k,u in enumerate(U3):
    ax[0].plot(g['dr'],g['Ka'][k],color=C[k],ls=LS[k],lw=1.3,label=rf'$u_{{0z}}={u:g}$')
    s=simA[k]; s=s[s[:,0]>0]
    ax[0].errorbar(s[:,0],s[:,1],s[:,2],fmt=MK[k],color=C[k],ms=3.5,mfc='white',mew=0.9,lw=0.8,capsize=0)
ax[0].set_xscale('log'); ax[0].set_xlim(1e-4,100); ax[0].set_xlabel(r'$D_r$')
for k,d in enumerate(DR3):
    ax[1].plot(g['u'],g['Kb'][k],color=C[k],ls=LS[k],lw=1.3,label=rf'$D_r={d:g}$')
    s=simB[k]; ax[1].errorbar(s[:,0],s[:,1],s[:,2],fmt=MK[k],color=C[k],ms=3.5,mfc='white',mew=0.9,lw=0.8,capsize=0)
ax[1].set_xlim(0,1); ax[1].set_xlabel(r'$u_{0z}$')
for A_ in ax[:2]:
    A_.axhline(1,color='gray',ls='--',lw=0.8,zorder=0); A_.set_ylim(0,2.1); A_.set_ylabel(r'$\mathcal{K}^{\rm st}$')
    A_.legend(loc='lower right',fontsize=7.5,frameon=False)
ax[0].text(2e-4,0.86,'1',color='gray',fontsize=8)
ax[1].text(0.93,0.86,'1',color='gray',fontsize=8)
M=g['map']; vmax=max(2.0,M.max()+0.02)
pc=ax[2].pcolormesh(g['mdr'],g['mu'],M,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=0,vcenter=1,vmax=vmax),shading='gouraud',rasterized=True)
ax[2].contour(g['mdr'],g['mu'],M,levels=[1],colors='k',linewidths=0.9)
okK&=g['kexc']>0
ax[2].plot(g['kr'][okK],g['ru'][okK],'k--',lw=1.2)
ax[2].plot(g['mr'][okM],g['mru'][okM],'k:',lw=1.5)
ax[2].set_xscale('log'); ax[2].set_xlim(1e-4,100); ax[2].set_ylim(0,1)
ax[2].set_xlabel(r'$D_r$'); ax[2].set_ylabel(r'$u_{0z}$')
ax[2].tick_params(right=False)
t=ax[2].secondary_yaxis('right'); t.set_yticks([ustar,uK]); t.set_yticklabels([r'$u_{0z}^{\star}$',r'$u_{0z}^{\mathcal{K}}$']); t.tick_params(direction='in',width=0.6,length=3)
cb=fig.colorbar(pc,ax=ax[2],pad=0.02); cb.set_label(r'$\mathcal{K}^{\rm st}$'); cb.set_ticks([0,0.5,1,1.5,2]); cb.outline.set_linewidth(0.6); cb.ax.tick_params(direction='in',width=0.6,length=3)
for A_,l in zip(ax,'abc'): A_.text(0.03,0.97,f'({l})',transform=A_.transAxes,va='top',fontsize=9)
fig.savefig(OUT/'fig4.pdf'); fig.savefig(OUT/'fig4.png',dpi=400)
# verify
dev=np.concatenate([np.abs(s[:,1]-s[:,3]) for s in simA+simB])
k0=g['Ka'][0]; j=np.argmax(k0)
txt=f"""passive K^st (v0=0): {solve(0.,D,1.,W,R,0.,0.)['K']:.4f}
peak K u0z=0: {k0[j]:.4f} at Dr={g['dr'][j]:.4f}
u0z=1, Dr=1e-4: K={g['Ka'][2][0]:.4f}
u0z^K = {uK:.4f}
u0z* (Eq. ustar, omega/r=2.5) = {ustar:.4f}
map K range: {M.min():.3f}..{M.max():.3f}
max |K_sim-K_th| over {len(dev)} plotted points = {dev.max():.4f}
"""
txt+=f"K ridge: Dr_max from {g['kr'][okK][0]:.4g} at u0z=0 to {g['kr'][okK].min():.3g} at u0z={g['ru'][okK][np.argmin(g['kr'][okK])]:.4f}; points with Dr<=1e-4: {(g['kr'][okK]<=1e-4).sum()}\nMSD ridge: Dr_max from {g['mr'][okM][0]:.4g} at u0z=0 to {g['mr'][okM].min():.3g} at u0z={g['mru'][okM][np.argmin(g['mr'][okM])]:.4f}; points with Dr<=1e-4: {(g['mr'][okM]<=1e-4).sum()}\n"
print(txt)
