# Discounted occupation of the industry chain (Lemma IV) from the tie, on the k = 0 runs.
import glob, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from lf_solve import profits
def chain(d):
    p=float(d['p']); r=float(d['r']); c=float(d['c']); L,F,eL,eF=d['L'],d['F'],d['eL'],d['eF']; N=len(L)-1
    pl,pf=profits(1.21,4.0,N); C=lambda e: c*e*e/2
    up=eL.astype(float).copy(); up[0]=2*eL[0]; up[-1]=0
    dn=(1-p)*eF.astype(float); dn[0]=0; rs=p*eF.astype(float); rs[0]=0
    n=N+1; s=np.arange(n)
    rows=np.r_[s[:-1], s[1:], s[1:], s]; cols=np.r_[s[:-1]+1, s[1:]-1, np.zeros(n-1,int), s]
    vals=np.r_[up[:-1], dn[1:], rs[1:], -(np.r_[up[:-1],0]+dn+rs)]
    Q=sp.csr_matrix((vals,(rows,cols)),shape=(n,n))
    # occupation from 0: mu^T (rI - Q) = e_0
    e0=np.zeros(n); e0[0]=1
    mu=spl.spsolve((r*sp.identity(n)-Q).T.tocsc(), e0)
    return dict(p=p,r=r,c=c,L=L,F=F,eL=eL,eF=eF,pl=pl,pf=pf,C=C,mu=mu,N=N,Q=Q)
if __name__=='__main__':
  for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
    d=np.load(fn); kap=float(d['kap'])
    if kap!=0 or float(d['p'])>1e-4: continue
    o=chain(d); p,r,mu,pl,pf,C,eL,eF,L,F=o['p'],o['r'],o['mu'],o['pl'],o['pf'],o['C'],o['eL'],o['eF'],o['L'],o['F']
    th=r/p; N=o['N']; s=np.arange(N+1); V0=L[0]; A=r*V0-pf.min(); x=L[1]-L[0]; d1=F[0]-F[1]
    w=r*mu; dpi=pf-pf[-1]
    MF=int(np.argmin(eF[1:]>=2*(1-1e-9)))+1; ML=int(np.argmin(eL[1:]>=2*(1-1e-9)))+1
    f=pl+pf-C(eL)-C(eF); f[0]=2*pl[0]-2*C(eL[0])
    E1l=np.sum(mu[1:]*(C(eF[1:])+A-dpi[1:])); E1r=2*eL[0]*d1*mu[0]
    E2l=np.sum(mu[1:]*(pl[1:]-C(eL[1:])-r*V0)); E2r=2*eL[0]*x*mu[0]
    sh=lambda a,b: w[a:b].sum()
    print(f"c={o['c']:g} th={th:.4f} p={p:.1e}: A={A:.4f}; r*S0={np.sum(w*f):.4f} vs 2rV0={2*r*V0:.4f}; E1 {E1l:.4g} vs {E1r:.4g}; E2 {E2l:.4g} vs {E2r:.4g}")
    print(f"   shares: tie {w[0]:.4f}, 1..29 {sh(1,30):.4f}, 30..M_F-1 {sh(30,MF):.4f}, M_F..M_L {sh(MF,ML+1):.4f}, beyond {sh(ML+1,N+1):.4f}; mass at N {w[-1]:.2e}")
    print(f"   averages: pi+pi {np.sum(w*(pl+pf)):.4f}, leader cost {np.sum(w[1:]*C(eL[1:])):.4f}, follower cost {np.sum(w[1:]*C(eF[1:])):.4f}, tie cost {w[0]*2*C(eL[0]):.4f}; "
          f"leader eff {np.sum(w[1:]*eL[1:]):.4f}, follower eff {np.sum(w[1:]*eF[1:]):.4f}; sqrt(p)<X> {np.sqrt(p)*np.sum(w*s):.3f}, sqrt(p)M_F {np.sqrt(p)*MF:.3f}, sqrt(p)M_L {np.sqrt(p)*ML:.3f}; <dpi> {np.sum(w*dpi):.4f}")
    # where the chain sits beyond M_L: mean and spread
    b=w[ML+1:]; sb=s[ML+1:]
    if b.sum()>0: print(f"   beyond M_L: mean gap - M_L = {np.sum(b*sb)/b.sum()-ML:.1f}, leader eff there {np.sum(b*eL[ML+1:])/b.sum():.4f}, follower eff {np.sum(b*eF[ML+1:])/b.sum():.4f}, flow {np.sum(b*f[ML+1:])/b.sum():.4f}")
