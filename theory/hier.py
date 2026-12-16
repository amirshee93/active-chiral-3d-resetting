"""Independent steady-state moment hierarchy for 3D chiral ABP with (partial) resetting.
Unknowns: <x^i y^j z^p ux^l uy^m uz^n>, total degree <= N (no reduction of |u|^2; consistent).
Generator: L f = v0 u.grad_r f + D lap_r f + Dr [lap_u f - E(E+1) f] + w(-uy d_ux + ux d_uy) f
Steady: <L f> - r<f> + r <f(a r, u0)> = 0.
"""
import itertools, numpy as np, sympy as sp
X=sp.symbols('x y z ux uy uz'); x,y,z,ux,uy,uz=X
v0,D,Dr,w,r,a,u0z=sp.symbols('v0 D D_r omega r a u0z',real=True)
u0=(sp.sqrt(1-u0z**2),0,u0z)

def monos(N):
    return [e for e in itertools.product(range(N+1),repeat=6) if sum(e)<=N]

def gen(f):
    n=sp.Poly(f,ux,uy,uz)
    out=v0*(ux*sp.diff(f,x)+uy*sp.diff(f,y)+uz*sp.diff(f,z))+D*sum(sp.diff(f,q,2) for q in (x,y,z))
    lapu=sum(sp.diff(f,q,2) for q in (ux,uy,uz))
    EE=0
    for (i,j,k),c in n.terms():
        d=i+j+k; EE+=d*(d+1)*c*ux**i*uy**j*uz**k
    out+=Dr*(lapu-EE)+w*(-uy*sp.diff(f,ux)+ux*sp.diff(f,uy))
    return sp.expand(out)

def build(N):
    M=monos(N); idx={m:i for i,m in enumerate(M)}
    rows=[];rhs=[]
    for m in M:
        if sum(m)==0: continue
        f=sp.Mul(*[q**e for q,e in zip(X,m)])
        g=gen(f)-r*f
        row={}
        for mon,c in sp.Poly(g,*X).terms():
            row[mon]=row.get(mon,0)+c
        # reset term r <f(a r,u0)>
        dr=m[0]+m[1]+m[2]
        uval=u0[0]**m[3]*u0[1]**m[4]*u0[2]**m[5]
        key=(m[0],m[1],m[2],0,0,0)
        row[key]=row.get(key,0)+r*a**dr*uval
        const=row.pop((0,)*6,0)
        rows.append(row); rhs.append(-const)
    unk=[m for m in M if sum(m)>0]
    return unk,rows,rhs

_cache={}
def numeric_solver(N=4):
    if N in _cache: return _cache[N]
    unk,rows,rhs=build(N); ui={m:i for i,m in enumerate(unk)}
    P=(v0,D,Dr,w,r,a,u0z)
    ents=[];
    for i,row in enumerate(rows):
        for m,c in row.items(): ents.append((i,ui[m],sp.lambdify(P,c,'numpy')))
    rh=[sp.lambdify(P,c,'numpy') for c in rhs]
    def solve(v0_,D_,Dr_,w_,r_,a_,u_):
        p=(v0_,D_,Dr_,w_,r_,a_,u_); n=len(unk)
        A=np.zeros((n,n)); b=np.array([float(f(*p)) for f in rh])
        for i,j,f in ents: A[i,j]+=float(f(*p))
        s=np.linalg.solve(A,b)
        g=lambda m: s[ui[m]]
        mean=np.array([g((1,0,0,0,0,0)),g((0,1,0,0,0,0)),g((0,0,1,0,0,0))])
        e=np.eye(3,dtype=int)
        S=np.array([[g(tuple(e[i]+e[j])+(0,0,0)) for j in range(3)] for i in range(3)])
        r2=np.trace(S)
        r4=sum(g(tuple(2*e[i]+2*e[j])+(0,0,0)) for i in range(3) for j in range(3))
        mu4=r2**2+2*np.sum(S**2)-2*np.sum(mean**2)**2
        return dict(mean=mean,S=S,r2=r2,r4=r4,K=r4/mu4-1)
    _cache[N]=(solve,len(unk)); return _cache[N]
