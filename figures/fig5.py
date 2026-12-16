"""Fig. 5 of 'Noise-enhanced spreading of a helical swimmer under stochastic resetting'.
Steady-state kurtosis K^st under partial resetting (r -> a r, u -> u0), r=1, omega=2.5, D=1, v0=10.
(a) the ballistic (D=0, D_r=0, u0z=0) and passive (v0=0) limits vs a (closed forms);
(b) K^st vs a at D_r=0.5 for u0z=0, 0.5, 1; (c) K^st vs D_r at u0z=0 for a=0, 0.3, 0.6, 0.9, with the passive
large-D_r values (1-a^2)/(1+a^2) marked on the right axis. Lines: closed forms / moment hierarchy theory/hier.py;
symbols: Langevin.
Data: data/kurtosis/K_vs_a_{ballistic,passive}.dat, K_vs_a_Dr=0.5_uz0=*.dat, K_vs_Dr_a=*_uz0=0.dat
(K^st columns; analysis/convert_kurtosis.py).
Usage (repo root): python figures/fig5.py   ->  figures/output/fig5.{pdf,png}
"""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
from hier import numeric_solver
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
solve,_=numeric_solver(4); R,D,W,V=1.,1.,2.5,10.
Kp=lambda a:(1-a**2)/(1+a**2)
Kb=lambda a:(1-a)**2*(1+a)*(7+4*a+4*a**2+a**3)/((1+a**2)*(1+a+a**2)*(5-2*a-a**2))
KD=REPO/'data'/'kurtosis'
load=lambda fn: np.loadtxt(KD/fn)[:,:4]     # x Kst Kst_err Kst_th
OUT=REPO/'figures'/'output'; OUT.mkdir(exist_ok=True)
sb=load('K_vs_a_ballistic.dat'); sp_=load('K_vs_a_passive.dat')
U=[0,0.5,1]; A=[0,0.3,0.6,0.9]
# panel (c): where two tabulated D_r lie closer than 0.05 decades, keep the one nearest a round value
def dedup_log(s, dlog=0.05):
    s=s[np.argsort(s[:,0])]
    out=[s[0]]
    def score(x):
        lx=np.log10(x)
        return min(abs(lx-np.round(lx)), abs(np.log10(x/5)-np.round(np.log10(x/5))), abs(x-np.round(x))/max(x,1e-12))
    for row in s[1:]:
        if np.log10(row[0]/out[-1][0])>=dlog:
            out.append(row)
        elif score(row[0])<score(out[-1][0]):
            out[-1]=row
    return np.array(out)
simB=[load(f'K_vs_a_Dr=0.5_uz0={u:g}.dat') for u in U]
simC=[dedup_log(load(f'K_vs_Dr_a={a:g}_uz0=0.dat')) for a in A]
aa=np.linspace(0,0.995,200); drs=np.logspace(-2,2,150)
thB=[[solve(V,D,0.5,W,R,a,u)['K'] for a in aa] for u in U]
thC=[[solve(V,D,d,W,R,a,0.)['K'] for d in drs] for a in A]
C=['#0072B2','#009E73','#D55E00','#CC79A7']; LS=['-','--',':','-.']; MK=['o','s','^','D']
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6,
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.minor.width':0.6,'ytick.minor.width':0.6,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.minor.size':1.6,'ytick.minor.size':1.6})
fig,ax=plt.subplots(1,3,figsize=(7.05,2.45),constrained_layout=True)
ea=dict(ms=3.5,mfc='white',mew=0.9,lw=0.8,capsize=0)
af=np.linspace(0,1,300)
ax[0].plot(af,Kb(af),'k-',lw=1.3,label='ballistic'); ax[0].plot(af,Kp(af),'--',color='gray',lw=1.3,label='passive')
ax[0].errorbar(sb[:,0],sb[:,1],sb[:,2],fmt='o',color='k',**ea); ax[0].errorbar(sp_[:,0],sp_[:,1],sp_[:,2],fmt='s',color='gray',**ea)
ax[0].set_ylim(-0.05,1.6); ax[1].set_ylim(-0.05,1.6)
for A_ in ax[:2]: A_.set_yticks(np.arange(0,1.41,0.2)); ax[0].legend(loc='upper right',fontsize=7.5,frameon=False)
for k,u in enumerate(U):
    ax[1].plot(aa,thB[k],color=C[k],ls=LS[k],lw=1.3,label=rf'$u_{{0z}}={u:g}$')
    s=simB[k]; ax[1].errorbar(s[:,0],s[:,1],s[:,2],fmt=MK[k],color=C[k],**ea)
ax[1].plot(af,Kb(af),'-',color='0.7',lw=0.7,zorder=0); ax[1].plot(af,Kp(af),'-',color='0.7',lw=0.7,zorder=0)
ax[1].legend(loc='upper right',fontsize=7.5,frameon=False); ax[1].text(0.05,0.08,r'$D_r=0.5$',transform=ax[1].transAxes)
for A_ in ax[:2]: A_.set_xlim(0,1); A_.set_xlabel(r'$a$'); A_.set_ylabel(r'$\mathcal{K}^{\rm st}$')
for k,a in enumerate(A):
    ax[2].plot(drs,thC[k],color=C[k],ls=LS[k],lw=1.3,label=rf'$a={a:g}$')
    s=simC[k]; ax[2].errorbar(s[:,0],s[:,1],s[:,2],fmt=MK[k],color=C[k],**ea)
ax[2].set_xscale('log'); ax[2].set_xlim(1e-2,1e2); ax[2].set_xlabel(r'$D_r$'); ax[2].set_ylabel(r'$\mathcal{K}^{\rm st}$')
ax[2].tick_params(axis='y',right=False)
import matplotlib.transforms as mt
tr=mt.blended_transform_factory(ax[2].transAxes,ax[2].transData)
for k,a in enumerate(A):
    ax[2].plot([0.955,1.0],[Kp(a)]*2,color=C[k],lw=2.2,transform=tr,clip_on=False,solid_capstyle='butt',zorder=5)
    ax[2].plot([1.0,1.035],[Kp(a)]*2,color=C[k],lw=2.2,transform=tr,clip_on=False,solid_capstyle='butt',zorder=5)
    ax[2].text(1.045,Kp(a),f'{Kp(a):.2f}',color=C[k],fontsize=6,va='center',transform=tr)

ax[2].legend(loc='upper right',fontsize=6.5,frameon=False,ncol=2,bbox_to_anchor=(1.0,1.0),columnspacing=0.8,handlelength=1.8); ax[2].text(0.97,0.6,r'$u_{0z}=0$',transform=ax[2].transAxes,ha='right'); ax[2].set_ylim(-0.08,2.5); ax[2].set_yticks(np.arange(0,2.51,0.5))
for A_,l in zip(ax,'abc'): A_.text(0.03,0.97,f'({l})',transform=A_.transAxes,va='top',fontsize=9)
fig.savefig(OUT/'fig5.pdf'); fig.savefig(OUT/'fig5.png',dpi=400)
devs=[np.abs(s[:,1]-s[:,3]) for s in [sb,sp_]+simB+simC]; dev=np.concatenate(devs)
h0=solve(0.,D,1.,0.,R,0.,0.)['K']; h1=solve(0.,D,1.,0.,R,0.6,0.)['K']; 
txt=f"""K_pas(0)={Kp(0):.6g}  K_bal(0)={Kb(0):.6g}
hierarchy passive (v0=0,Dr=1) a=0: {h0:.6f} (closed {Kp(0):.6f}); a=0.6: {h1:.6f} (closed {Kp(0.6):.6f})
hierarchy Dr=100,u0z=0: a=0.3 {thC[1][-1]:.5f} vs K_pas {Kp(0.3):.5f}; a=0.9 {thC[3][-1]:.5f} vs {Kp(0.9):.5f}
hierarchy Dr=0.5 u0z=0 a=0: {thB[0][0]:.5f}
max |K_sim-K_th| limits(a): ballistic {devs[0].max():.4f}, passive {devs[1].max():.4f}
max |K_sim-K_th| (b): {max(d.max() for d in devs[2:5]):.4f}; (c): {max(d.max() for d in devs[5:]):.4f}; overall {dev.max():.4f} over {len(dev)} points
"""
print(txt)
