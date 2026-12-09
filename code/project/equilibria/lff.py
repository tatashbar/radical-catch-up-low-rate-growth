# Fast O(N) policy-evaluation version of the solver in code/lf_solve.py (identical HJBs), quadratic cost C=c e^2/2 capped at eb.
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.linalg import solve_banded
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from lf_solve import profits
_PC={}
def prof(N):
    if N not in _PC:
        pl,pf=profits(1.21,4.0,min(N,300))
        PL=np.full(N+1,pl[-1]); PF=np.full(N+1,pf[-1]); PL[:len(pl)]=pl; PF[:len(pf)]=pf
        _PC[N]=(PL,PF)
    return _PC[N]
def evaluate(r,p,eL,eF,pl,pf,c,kap):
    N=len(eL)-1; C=lambda e: c*e*e/2
    up=eL[1:].copy(); up[-1]=0.0; dn=kap+(1-p)*eF[1:]; rs=p*eF[1:]
    diag=r+up+dn+rs
    ab=np.zeros((3,N)); ab[1]=diag; ab[0,1:]=-up[:-1]; ab[2,:-1]=-dn[1:]
    # unknowns X_1..X_N ; equation s: diag X_s - up X_{s+1} - dn X_{s-1} = b_s + (rs_s) V0 + [s==1] dn_1 V0
    e1=np.zeros(N); e1[0]=dn[0]
    rhsV=rs+e1
    bl=pl[1:]-C(up); bf=pf[1:]-C(eF[1:])
    sol=solve_banded((1,1),ab,np.column_stack([bl,bf,rhsV]))
    aL,aF,bV=sol[:,0],sol[:,1],sol[:,2]
    e0=eL[0]
    # (r+2e0)V0 = pl0 - C(e0) + e0 (aL1 + bV1 V0) + e0 (aF1 + bV1 V0)
    V0=(pl[0]-C(e0)+e0*(aL[0]+aF[0]))/(r+2*e0-2*e0*bV[0])
    L=np.concatenate([[V0],aL+bV*V0]); F=np.concatenate([[V0],aF+bV*V0])
    return V0,L,F
def stationary(p,eL,eF,kap):
    N=len(eL)-1; up=eL.copy(); up[N]=0
    rows=[0];cols=[1];vals=[2*eL[0]]
    rows+=list(range(1,N)); cols+=list(range(2,N+1)); vals+=list(up[1:N])
    rows+=list(range(1,N+1)); cols+=list(range(0,N)); vals+=list(kap+(1-p)*eF[1:])
    rows+=list(range(1,N+1)); cols+=[0]*N; vals+=list(p*eF[1:])
    Q=sp.csr_matrix((vals,(rows,cols)),shape=(N+1,N+1)); out=np.asarray(Q.sum(1)).ravel(); Q=(Q-sp.diags(out)).tocsc()
    M=Q.T.tolil(); M[0,:]=1.0; rhs=np.zeros(N+1); rhs[0]=1
    return spl.spsolve(M.tocsc(),rhs)
def solve(r,p,eb=2.0,c=1.0,kap=0.01,N=600,iters=50000,damp=0.3,init=None,tol=1e-10,verbose=False,adapt=True):
    bad=0; dprev=np.inf
    pl,pf=prof(N); BR=lambda g: np.clip(g/c,0,eb)
    eL=np.full(N+1,eb); eF=np.zeros(N+1)
    if init is not None:
        a,b=init; m=min(len(a),N+1); eL[:m]=a[:m]; eF[:m]=b[:m]; eL[m:]=a[-2]; eF[m:]=b[-1]
    for it in range(iters):
        V0,L,F=evaluate(r,p,eL,eF,pl,pf,c,kap)
        gL=np.zeros(N+1); gL[:N]=L[1:]-L[:N]
        gF=np.zeros(N+1); gF[1:]=(1-p)*(F[:N]-F[1:])+p*(V0-F[1:])
        nL=BR(gL); nF=BR(gF); nL[N]=0; nF[0]=0
        d=max(abs(nL-eL).max(),abs(nF-eF).max())
        if adapt:
            if it>0 and d>dprev: bad+=1
            else: bad=max(bad-1,0)
            if bad>=5: damp=max(damp*0.5,0.005); bad=0
            dprev=d
        eL=(1-damp)*eL+damp*nL; eF=(1-damp)*eF+damp*nF
        if d<tol: break
    V0,L,F=evaluate(r,p,eL,eF,pl,pf,c,kap)
    mu=stationary(p,eL,eF,kap); ss=np.arange(N+1)
    g=np.log(1.21)*np.sum(mu[1:]*(kap+eF[1:]*((1-p)+p*ss[1:])))
    return dict(damp=damp,g=g,meangap=np.sum(mu*ss),tail=mu[-20:].sum(),it=it,d=d,eL=eL,eF=eF,mu=mu,L=L,F=F,V0=V0,pl=pl,pf=pf)
def stretch(a,f,N):
    # stretch a policy profile by factor f in the gap variable (warm start for smaller p)
    x=np.arange(N+1)/f; return np.interp(x,np.arange(len(a)),a)
