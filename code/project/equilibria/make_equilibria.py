# sweep p->0 at fixed theta, save equilibria, check class M, (S), N-sensitivity
import numpy as np, time, sys
from lff import solve, stretch
c=float(sys.argv[1]); th=float(sys.argv[2]); kap=float(sys.argv[3]); tag=sys.argv[4]
plist=[(5e-3,800),(1.5e-3,1000),(5e-4,1500),(1.5e-4,2000),(5e-5,3000),(1.5e-5,5000),(5e-6,8000),(1.5e-6,12000),(5e-7,20000)]
init=None; damp=0.3
for p,N in plist:
    t=time.time()
    if init is not None:
        f=np.sqrt(10/3) if str(p)[0]=='1' else np.sqrt(3)
        init=(stretch(init[0],f,N),stretch(init[1],1.0,N))
    R=solve(th*p,p,c=c,kap=kap,N=N,init=init,damp=damp,iters=100000,tol=1e-9); init=(R['eL'],R['eF'])
    damp=max(R['damp'],0.02)
    L,F,eL,eF=R['L'],R['F'],R['eL'],R['eF']
    monoL=np.min(np.diff(L[:-1])); monoF=np.max(np.diff(F[1:]))   # L nondecreasing, F nonincreasing (ignore truncation end)
    S_ok=np.min(eF[1:-1])-eF[-1]
    S=int(np.argmax(eL<0.999*2.0))
    print(f"{tag} p={p:g} N={N} rV0={th*p*R['V0']:.5f} g={R['g']:.4f} meangap={R['meangap']:.1f} it={R['it']} d={R['d']:.1e} S={S} einf={eF[-1]:.4f} minDL={monoL:.1e} maxDF={monoF:.1e} minEF-einf={S_ok:.1e} t={time.time()-t:.0f}s",flush=True)
    np.savez_compressed(f"eq_{tag}_p{p:g}.npz",eL=eL,eF=eF,L=L,F=F,mu=R['mu'],r=th*p,p=p,c=c,kap=kap,N=N,d=R['d'])
