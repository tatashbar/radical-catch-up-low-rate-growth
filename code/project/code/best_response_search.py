# Search for a second (lazy-leader) MPE on the box k = 0, c = 1, quadratic cost, cap 2,
# from very different starting policies. Vectorised version of lf_solve.solve (same equations).
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from lf_solve import profits
def solve(r, p, N, eL, eF, c=1.0, eb=2.0, iters=4000, damp=0.3, tol=1e-10):
    pl, pf = profits(1.21, 4.0, N); C = lambda e: c*e*e/2; BR = lambda g: np.clip(g/c, 0, eb)
    s = np.arange(1, N+1); iL = s; iF = N + s; n = 2*N + 1
    for it in range(iters):
        e0 = eL[0]; up = np.r_[eL[1:N], 0.0]; dn = (1 - p)*eF[1:]; rs = p*eF[1:]
        rows = [0, 0, 0]; cols = [0, 1, N+1]; vals = [r + 2*e0, -e0, -e0]
        b = np.zeros(n); b[0] = pl[0] - C(e0)
        for base, idx in ((iL, 0), (iF, 1)):
            rows += list(base); cols += list(base); vals += list(r + up + dn + rs)
            m = s < N; rows += list(base[m]); cols += list(base[m] + 1); vals += list(-up[m])
            prev = np.where(s == 1, 0, base - 1); rows += list(base); cols += list(prev); vals += list(-dn)
            rows += list(base); cols += [0]*N; vals += list(-rs)
        b[iL] = pl[1:] - C(up); b[iF] = pf[1:] - C(eF[1:])
        v = spl.spsolve(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), b)
        V0 = v[0]; L = np.r_[V0, v[1:N+1]]; F = np.r_[V0, v[N+1:]]
        gL = np.r_[L[1:] - L[:-1], 0.0]
        gF = np.r_[0.0, (1 - p)*(F[:-1] - F[1:]) + p*(V0 - F[1:])]
        nL = BR(gL); nF = BR(gF); nL[N] = 0; nF[0] = 0
        dd = max(abs(nL - eL).max(), abs(nF - eF).max())
        eL = (1 - damp)*eL + damp*nL; eF = (1 - damp)*eF + damp*nF
        if dd < tol: break
    return dict(L=L, F=F, eL=eL, eF=eF, it=it, d=dd)
if __name__ == '__main__':
    fn = '../equilibria/eq_c1th16k0_p0.00015.npz'
    d = np.load(fn); p = float(d['p']); r = float(d['r']); N = len(d['L']) - 1
    _, pf = profits(1.21, 4.0, N)
    print(f'reference run: p={p:g} theta={r/p:g} N={N} d1={d["F"][0]-d["F"][1]:.3f} A={r*d["L"][0]-pf.min():.5f}', flush=True)
    rng = np.random.default_rng(16)
    inits = {'stored equilibrium': (d['eL'].copy(), d['eF'].copy()),
             'all zero': (np.zeros(N+1), np.zeros(N+1)),
             'leader lazy, follower at cap': (np.zeros(N+1), np.full(N+1, 2.0)),
             'leader races to gap 5 only': (np.r_[np.full(6, 2.0), np.zeros(N-5)], np.zeros(N+1)),
             'both 0.1': (np.full(N+1, 0.1), np.full(N+1, 0.1)),
             'random 1': (rng.uniform(0, 2, N+1), rng.uniform(0, 2, N+1)),
             'random 2': (rng.uniform(0, 0.5, N+1), rng.uniform(0, 0.5, N+1))}
    for name, (eL, eF) in inits.items():
        for damp in (0.3, 0.05):
            R = solve(r, p, N, eL, eF, damp=damp, iters=4000 if damp == 0.3 else 20000)
            L, F = R['L'], R['F']
            print(f'  {name:30s} damp={damp}: iters={R["it"]}, last change={R["d"]:.1e}, d1={F[0]-F[1]:.3f}, A={r*L[0]-pf.min():.5f}, '
                  f'tie effort={R["eL"][0]:.3f}, max|eL-eL*|={np.abs(R["eL"]-d["eL"]).max():.1e}, max|eF-eF*|={np.abs(R["eF"]-d["eF"]).max():.1e}', flush=True)
