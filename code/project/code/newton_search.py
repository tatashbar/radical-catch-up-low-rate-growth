# Semismooth Newton on the MPE equations (values only; efforts are the best responses to the values).
# Unlike damped best-response iteration, Newton's method also converges to unstable fixed points, so it tests the
# lazy range (d1 < 2.2/A) without the stability caveat. k = 0, c = 1, cap 2.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys
from lf_solve import profits
eb = 2.0
def clip(x): return np.clip(x, 0.0, eb)
def dclip(x): return ((x > 0) & (x < eb)).astype(float)
class Model:
    def __init__(s, r, p, N):
        s.r, s.p, s.N = r, p, N; s.pl, s.pf = profits(1.21, 4.0, N)
    def unpack(s, v):
        N = s.N; V0 = v[0]; L = np.r_[V0, v[1:N+1]]; F = np.r_[V0, v[N+1:]]; return V0, L, F
    def efforts(s, v):
        V0, L, F = s.unpack(v); p = s.p
        gL = np.r_[L[1:] - L[:-1], 0.0]                      # ell_{s+1}, s = 0..N (0 at N)
        G = np.r_[0.0, (1 - p)*(F[:-1] - F[1:]) + p*(V0 - F[1:])]
        eL = clip(gL); eL[-1] = 0; eF = clip(G); eF[0] = 0
        return gL, G, eL, eF
    def resid(s, v):
        N, r, p = s.N, s.r, s.p; V0, L, F = s.unpack(v); gL, G, eL, eF = s.efforts(v)
        e0 = eL[0]; R = np.zeros(2*N + 1)
        R[0] = (r + 2*e0)*V0 - e0*L[1] - e0*F[1] - s.pl[0] + e0*e0/2
        up = eL[1:]; ef = eF[1:]; Ls = L[1:]; Fs = F[1:]
        Lp = np.r_[L[2:], 0.0]; Fp = np.r_[F[2:], 0.0]
        R[1:N+1] = r*Ls + up*(Ls - Lp) + up*up/2 + ef*((1 - p)*(Ls - L[:-1]) + p*(Ls - V0)) - s.pl[1:]
        R[N+1:] = r*Fs + up*(Fs - Fp) + ef*((1 - p)*(Fs - F[:-1]) + p*(Fs - V0)) + ef*ef/2 - s.pf[1:]
        return R
    def jac(s, v):
        N, r, p = s.N, s.r, s.p; V0, L, F = s.unpack(v); gL, G, eL, eF = s.efforts(v)
        rows, cols, vals = [], [], []
        def add(i, j, x): rows.append(i); cols.append(j); vals.append(x)
        iL = lambda k: 0 if k == 0 else k
        iF = lambda k: 0 if k == 0 else N + k
        e0 = eL[0]; c0 = 2*V0 - L[1] - F[1] + e0; de0 = dclip(gL[0])
        add(0, 0, r + 2*e0 - c0*de0); add(0, iL(1), -e0 + c0*de0); add(0, iF(1), -e0)
        for k in range(1, N + 1):
            up = eL[k]; ef = eF[k]; dup = dclip(gL[k]) if k < N else 0.0; dG = dclip(G[k])
            # leader row k
            i = iL(k); add(i, iL(k), r + up + ef); 
            if k < N: add(i, iL(k + 1), -up)
            add(i, iL(k - 1), -(1 - p)*ef); add(i, 0, -p*ef)
            Lam = (1 - p)*(L[k] - L[k - 1]) + p*(L[k] - V0)           # coefficient of eF_k
            if dG:
                add(i, iF(k - 1), Lam*(1 - p)); add(i, iF(k), -Lam); add(i, 0, Lam*p)
            # follower row k
            i = iF(k); add(i, iF(k), r + up + ef)
            if k < N: add(i, iF(k + 1), -up)
            add(i, iF(k - 1), -(1 - p)*ef); add(i, 0, -p*ef)
            if dup:
                dk = F[k] - F[k + 1]
                add(i, iL(k + 1), dk); add(i, iL(k), -dk)
        return sp.csr_matrix((vals, (rows, cols)), shape=(2*N + 1, 2*N + 1))
    def evaluate(s, eL, eF):
        # values of the given policies (linear solve), used as Newton's starting point
        N, r, p = s.N, s.r, s.p; e0 = eL[0]; n = 2*N + 1; rows, cols, vals = [0, 0, 0], [0, 1, N + 1], [r + 2*e0, -e0, -e0]
        b = np.zeros(n); b[0] = s.pl[0] - e0*e0/2
        for k in range(1, N + 1):
            up = eL[k] if k < N else 0.0; dn = (1 - p)*eF[k]; rs = p*eF[k]
            for base, flow, ef in ((0, s.pl[k] - up*up/2, None), (N, s.pf[k] - eF[k]**2/2, None)):
                i = base + k; rows += [i]; cols += [i]; vals += [r + up + dn + rs]
                if k < N: rows += [i]; cols += [base + k + 1]; vals += [-up]
                rows += [i]; cols += [0 if k == 1 else base + k - 1]; vals += [-dn]
                rows += [i]; cols += [0]; vals += [-rs]; b[i] = flow
        return spl.spsolve(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), b)
    def newton(s, v, it=200, tol=1e-9):
        R = s.resid(v); nr = np.linalg.norm(R, np.inf)
        for k in range(it):
            if nr < tol: return v, nr, k
            dv = spl.spsolve(s.jac(v).tocsc(), -R); t = 1.0
            while t > 1e-6:
                v2 = v + t*dv; R2 = s.resid(v2); n2 = np.linalg.norm(R2, np.inf)
                if np.isfinite(n2) and n2 < (1 - 1e-4*t)*nr: break
                t /= 2
            v, R, nr = v2, R2, n2
        return v, nr, it
if __name__ == '__main__':
    fn = sys.argv[1] if len(sys.argv) > 1 else '../equilibria/eq_c1th16k0_p0.00015.npz'
    d = np.load(fn); p = float(d['p']); r = float(d['r']); N = len(d['L']) - 1; m = Model(r, p, N)
    pmin = m.pf.min(); d1s = d['F'][0] - d['F'][1]; As = r*d['L'][0] - pmin
    vs = np.r_[d['L'][0], d['L'][1:], d['F'][1:]]
    print(f'{fn}: p={p:g} theta={r/p:g} N={N}; stored d1={d1s:.4f}, A={As:.5f}; residual of stored = {np.linalg.norm(m.resid(vs), np.inf):.1e}', flush=True)
    rng = np.random.default_rng(18)
    starts = {}
    for D in (0.5, 2.0, 5.0, 10.0, 15.0, 20.0):     # lazy starts: a value profile with tie loss exactly D, built by hand
        starts[f'lazy profile, d1={D:g}'] = ('profile', D)
    starts['all efforts zero'] = ('pol', (np.zeros(N + 1), np.zeros(N + 1)))
    starts['leader lazy, follower at cap'] = ('pol', (np.zeros(N + 1), np.full(N + 1, 2.0)))
    starts['leader races to gap 3'] = ('pol', (np.r_[np.full(4, 2.0), np.zeros(N - 3)], np.zeros(N + 1)))
    starts['both 0.3'] = ('pol', (np.full(N + 1, 0.3), np.full(N + 1, 0.3)))
    for j in range(4): starts[f'random {j+1}'] = ('pol', (rng.uniform(0, 2, N + 1), rng.uniform(0, 2, N + 1)))
    for name, (kind, arg) in starts.items():
        if kind == 'pol': v0 = m.evaluate(*arg)
        else:
            # stored equilibrium values with the follower's losses rescaled so that d1 = D near the tie
            D = arg; F = d['F'].copy(); dd = F[:-1] - F[1:]; sc = np.minimum(1.0, D/np.maximum(dd, 1e-12))
            F2 = F[0] - np.r_[0, np.cumsum(dd*sc)]; v0 = np.r_[d['L'][0], d['L'][1:], F2[1:]]
        V0, L, F = m.unpack(v0)
        v, nr, k = m.newton(v0)
        V0, L, F = m.unpack(v); d1 = F[0] - F[1]; A = r*V0 - pmin
        same = np.abs(v - vs).max()/np.abs(vs).max()
        print(f'  {name:30s}: start d1={m.unpack(v0)[2][0]-m.unpack(v0)[2][1]:9.3f} -> Newton steps={k:3d}, residual={nr:.1e}, d1={d1:.4f}, A={A:.5f}, rel. distance to stored MPE={same:.1e}', flush=True)
