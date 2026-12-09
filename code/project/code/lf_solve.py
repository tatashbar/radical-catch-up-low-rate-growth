# LMS step-by-step duopoly with radical catch-up prob p. Policy iteration on the
# continuous-time HJBs, cost C(e)=c*e + eps*e^2/2 (eps->0: linear LMS cost; selection by vanishing convexity).
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys
def profits(lam,sig,N):
    from scipy.optimize import brentq
    pl=np.zeros(N+1); pf=np.zeros(N+1)
    for s in range(N+1):
        if s>300: pl[s]=pl[300]; pf[s]=pf[300]; continue
        if s==0: rho=1.0
        else:
            f=lambda rho: rho**sig - lam**(-s)*(sig*rho**(sig-1)+1)/(sig+rho**(sig-1))
            rho=brentq(f,1e-300,1.0)
        x=rho**(1-sig); pl[s]=x/(sig+x); pf[s]=1/(sig*x+1)
    return pl,pf
def solve(r,p,lam=1.21,sig=4.0,kap=0.01,eb=0.4,c=3.0,eps=1e-3,N=300,iters=3000,damp=0.3,init=None,quad=False):
    pl,pf=profits(lam,sig,N)
    C=(lambda e: c*e*e/2) if quad else (lambda e: c*e+eps*e*e/2)
    BR=(lambda g: np.clip(g/c,0,eb)) if quad else (lambda g: np.clip((g-c)/eps,0,eb))
    eL=np.full(N+1,eb); eF=np.zeros(N+1); 
    if init is not None: eL,eF=init[0].copy(),init[1].copy()
    # unknown vector: [V0, L1..LN, F1..FN]  size 2N+1
    n=2*N+1; iL=lambda s: s if s>0 else 0; iF=lambda s: N+s if s>0 else 0
    for it in range(iters):
        rows=[];cols=[];vals=[];b=np.zeros(n)
        def add(i,j,v): rows.append(i);cols.append(j);vals.append(v)
        e0=eL[0]
        add(0,0,r+2*e0); add(0,iL(1),-e0); add(0,iF(1),-e0); b[0]=pl[0]-C(e0)
        for s in range(1,N+1):
            up=eL[s] if s<N else 0.0; dn=kap+(1-p)*eF[s]; rs=p*eF[s]
            i=iL(s); add(i,i,r+up+dn+rs)
            if up: add(i,iL(s+1),-up)
            add(i,iL(s-1),-dn); add(i,0,-rs); b[i]=pl[s]-C(up)
            i=iF(s); add(i,i,r+up+dn+rs)
            if up: add(i,iF(s+1),-up)
            add(i,iF(s-1),-dn); add(i,0,-rs); b[i]=pf[s]-C(eF[s])
        A=sp.csr_matrix((vals,(rows,cols)),shape=(n,n))
        v=spl.spsolve(A,b); V0=v[0]; L=np.concatenate([[V0],v[1:N+1]]); F=np.concatenate([[V0],v[N+1:]])
        gL=np.zeros(N+1); gL[:N]=L[1:]-L[:N]; gL[0]=L[1]-V0
        gF=np.zeros(N+1); gF[1:]=(1-p)*(F[:N]-F[1:])+p*(V0-F[1:])
        nL=BR(gL); nF=BR(gF); nL[N]=0; nF[0]=0
        d=max(abs(nL-eL).max(),abs(nF-eF).max())
        eL=(1-damp)*eL+damp*nL; eF=(1-damp)*eF+damp*nF
        if d<1e-10: break
    # stationary distribution
    Q=sp.lil_matrix((N+1,N+1)); Q[0,1]=2*eL[0]
    for s in range(1,N+1):
        if s<N: Q[s,s+1]=eL[s]
        Q[s,s-1]=Q[s,s-1]+kap+(1-p)*eF[s]; Q[s,0]=Q[s,0]+p*eF[s]
    Q=Q.tocsr(); out=np.asarray(Q.sum(1)).ravel(); Q=Q-sp.diags(out)
    A=sp.vstack([Q.T,sp.csr_matrix(np.ones((1,N+1)))]).tocsr(); bb=np.zeros(N+2); bb[-1]=1
    mu=spl.lsqr(A,bb,atol=1e-14,btol=1e-14,iter_lim=200000)[0]
    s=np.arange(N+1)
    g=np.log(lam)*np.sum(mu[1:]*(kap+eF[1:]*((1-p)+p*s[1:])))
    gfront=np.log(lam)*(mu[0]*2*eL[0]+np.sum(mu[1:N]*eL[1:N]))
    return dict(g=g,gfront=gfront,meangap=np.sum(mu*s),tail=mu[-10:].sum(),it=it,d=d,eL=eL,eF=eF,mu=mu,L=L,F=F)
if __name__=="__main__":
    quad = len(sys.argv)>1 and sys.argv[1]=='quad'
    for p in [0.0,0.01,0.05,0.2]:
        init=None
        for r in [0.2,0.1,0.05,0.02,0.01,0.005,0.002,0.001]:
            R=solve(r,p,init=init,quad=quad); init=(R['eL'],R['eF'])
            kF=np.nonzero(R['eF']>1e-6)[0]
            print(f"p={p} r={r} g={R['g']:.5f} gfront={R['gfront']:.5f} meangap={R['meangap']:.2f} tail={R['tail']:.1e} it={R['it']} d={R['d']:.1e} eF[1,5,20,100]={R['eF'][[1,5,20,100]].round(4)} eL[1,5,20,100]={R['eL'][[1,5,20,100]].round(3)}",flush=True)
