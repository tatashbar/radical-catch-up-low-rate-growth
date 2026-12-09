# T3 core: truncated LMS duopoly with radical catch-up, relative-value parametrisation.
# Unknown z = (a, hL_1..hL_N, hF_1..hF_N, mu_0..mu_N), size 3N+2.
#   V0 = a/r, L_s = a/r + hL_s, F_s = a/r + hF_s (hL_0 = hF_0 = 0).  Regular also at r = 0
#   (average-reward limit).  Equations Phi(z; r) = 0:
#   row 0      : a - pi_0 - Csh(hL1) - eta0*hF1                         (tie)
#   rows 1..N  : a + r hL_s - pi_s - Csh(hL_{s+1}-hL_s)[s<N] - (kap+(1-p)e_s)(hL_{s-1}-hL_s) + p e_s hL_s
#   rows N+1..2N: a + r hF_s - pi_{-s} - eta_s (hF_{s+1}-hF_s)[s<N] - kap (hF_{s-1}-hF_s) - Csh(G_s)
#   rows 2N+1..3N+1: mu balance at j=1..N, then normalisation sum mu - 1.
#   eta_s = BR(hL_{s+1}-hL_s) (s>=1, s<N), eta_N=0, eta0=BR(hL1); e_s = BR(G_s), G_s=(1-p)(hF_{s-1}-hF_s) - p hF_s.
# Growth g = ln(lam) sum_{s>=1} mu_s (kap + e_s((1-p)+p s)).
import numpy as np
from scipy.optimize import brentq

def profits(lam, sig, N):
    pl = np.zeros(N+1); pf = np.zeros(N+1)
    for s in range(N+1):
        if s == 0:
            rho = 1.0
        else:
            f = lambda rho: rho**sig - lam**(-s)*(sig*rho**(sig-1)+1)/(sig+rho**(sig-1))
            rho = brentq(f, 1e-300, 1.0, xtol=1e-300, rtol=1e-15, maxiter=500)
        x = rho**(1-sig); pl[s] = x/(sig+x); pf[s] = 1/(sig*x+1)
    return pl, pf

class Model:
    def __init__(s, N=600, p=0.005, lam=1.21, sig=4.0, kap=0.01, c=1.0, eb=2.0):
        s.N, s.p, s.lam, s.sig, s.kap, s.c, s.eb = N, p, lam, sig, kap, c, eb
        s.pl, s.pf = profits(lam, sig, N)
        s.n = 3*N+2
        s.modeL = np.zeros(N+1, int); s.modeF = np.zeros(N+1, int)
    # mode: 0 natural, 1 force linear piece (y/c), 2 force cap (eb), 3 force zero
    def BR(s, y, mode=None):
        y = np.asarray(y, float); out = np.clip(y/s.c, 0.0, s.eb)
        if mode is None: return out
        mode = np.asarray(mode)
        return np.where(mode == 1, y/s.c, np.where(mode == 2, s.eb, np.where(mode == 3, 0.0, out)))
    def dBR(s, y, mode=None):
        y = np.asarray(y, float); out = ((y > 0) & (y < s.c*s.eb)).astype(float)/s.c
        if mode is None: return out
        mode = np.asarray(mode)
        return np.where(mode == 1, 1.0/s.c, np.where(mode >= 2, 0.0, out))
    def Csh(s, y, mode=None):
        y = np.asarray(y, float); out = np.where(y <= 0, 0.0, y*y/(2*s.c))
        out = np.where(y >= s.c*s.eb, s.eb*y - s.c*s.eb**2/2, out)
        if mode is None: return out
        mode = np.asarray(mode)
        return np.where(mode == 1, y*y/(2*s.c), np.where(mode == 2, s.eb*y - s.c*s.eb**2/2, np.where(mode == 3, 0.0, out)))
    def split(s, z):
        N = s.N; a = z[0]
        hL = np.concatenate([[0.0], z[1:N+1]]); hF = np.concatenate([[0.0], z[N+1:2*N+1]])
        mu = z[2*N+1:]
        return a, hL, hF, mu
    def policies(s, z):
        N, p = s.N, s.p; a, hL, hF, mu = s.split(z)
        yL = np.zeros(N+1); yL[:N] = hL[1:] - hL[:N]          # leader gain at s (s=0: hL1)
        G = np.zeros(N+1); G[1:] = (1-p)*(hF[:N]-hF[1:]) - p*hF[1:]
        eta = s.BR(yL, s.modeL); eta[N] = 0.0
        e = s.BR(G, s.modeF); e[0] = 0.0
        return yL, G, eta, e
    def Phi(s, z, r):
        N, p, kap = s.N, s.p, s.kap; a, hL, hF, mu = s.split(z)
        yL, G, eta, e = s.policies(z)
        out = np.zeros(s.n)
        out[0] = a - s.pl[0] - s.Csh(yL[0], s.modeL[0]) - eta[0]*hF[1]
        S = np.arange(1, N+1)
        cs = s.Csh(yL[1:], s.modeL[1:]); cs[-1] = 0.0
        out[1:N+1] = a + r*hL[S] - s.pl[S] - cs - (kap+(1-p)*e[S])*(hL[S-1]-hL[S]) + p*e[S]*hL[S]
        up = np.zeros(N); up[:N-1] = eta[S[:-1]]*(hF[S[:-1]+1]-hF[S[:-1]])
        out[N+1:2*N+1] = a + r*hF[S] - s.pf[S] - up - kap*(hF[S-1]-hF[S]) - s.Csh(G[S], s.modeF[S])
        # mu balance
        upr = eta.copy(); upr[0] = 2*eta[0]
        dn = np.zeros(N+1); dn[1:] = kap + (1-p)*e[1:]
        outr = np.zeros(N+1); outr[1:] = eta[1:] + kap + e[1:]
        bal = mu[S]*outr[S] - mu[S-1]*upr[S-1]
        bal[:-1] -= mu[S[:-1]+1]*dn[S[:-1]+1]
        out[2*N+1:3*N+1] = bal
        out[3*N+1] = mu.sum() - 1.0
        return out
    def growth(s, z):
        N, p = s.N, s.p; a, hL, hF, mu = s.split(z); yL, G, eta, e = s.policies(z)
        S = np.arange(1, N+1)
        return np.log(s.lam)*np.sum(mu[S]*(s.kap + e[S]*((1-p)+p*S)))
    def jac(s, z, r):
        """Generalised Jacobian (dense) at z, using dBR at the point."""
        import scipy.sparse as sp
        N, p, kap, c = s.N, s.p, s.kap, s.c; a, hL, hF, mu = s.split(z)
        yL, G, eta, e = s.policies(z)
        bL = s.dBR(yL, s.modeL); bL[N] = 0.0; bF = s.dBR(G, s.modeF); bF[0] = 0.0
        csd = s.BR(yL, s.modeL); csd[N] = 0.0   # Csh' = BR
        Gd = s.BR(G, s.modeF)
        R, C, V = [], [], []
        def add(i, j, v): R.append(i); C.append(j); V.append(v)
        iL = lambda k: k        # hL_k column (k>=1)
        iF = lambda k: N+k
        im = lambda k: 2*N+1+k
        # row 0
        add(0, 0, 1.0); add(0, iL(1), -csd[0] - bL[0]*hF[1]); add(0, iF(1), -eta[0])
        for k in range(1, N+1):
            i = k
            add(i, 0, 1.0)
            # dG_k/d hF_{k-1} = (1-p), d hF_k = -(1-p)-p = -1
            dLk = hL[k-1]-hL[k]
            coefG = -(1-p)*bF[k]*dLk + p*bF[k]*hL[k]   # d/dG of [-(kap+(1-p)e)dLk + p e hL_k]
            add(i, iL(k), r + (kap+(1-p)*e[k]) + p*e[k] + (csd[k] if k < N else 0.0))
            if k < N: add(i, iL(k+1), -csd[k])
            if k > 1: add(i, iL(k-1), -(kap+(1-p)*e[k]))
            if k > 1: add(i, iF(k-1), coefG*(1-p))
            add(i, iF(k), coefG*(-1.0))
            # follower row
            i = N+k
            add(i, 0, 1.0)
            dF = (hF[k+1]-hF[k]) if k < N else 0.0
            add(i, iF(k), r + (eta[k] if k < N else 0.0) + kap + Gd[k]*1.0)
            if k < N:
                add(i, iF(k+1), -eta[k])
                # eta_k = BR(hL_{k+1}-hL_k)
                add(i, iL(k+1), -bL[k]*dF); add(i, iL(k), bL[k]*dF)
            if k > 1:
                add(i, iF(k-1), -kap - Gd[k]*(1-p))
        # mu rows: bal_j = mu_j outr_j - mu_{j-1} upr_{j-1} - mu_{j+1} dn_{j+1}
        for j in range(1, N+1):
            i = 2*N+j
            outr = (eta[j] if j < N else 0.0) + kap + e[j]
            add(i, im(j), outr)
            upr = 2*eta[0] if j == 1 else eta[j-1]
            add(i, im(j-1), -upr)
            if j < N: add(i, im(j+1), -(kap+(1-p)*e[j+1]))
            # derivatives wrt h through policies
            if j < N:  # d outr / d eta_j
                add(i, iL(j+1), mu[j]*bL[j]); add(i, iL(j), -mu[j]*bL[j])
            # d outr/d e_j : e_j=BR(G_j)
            for (col, dg) in ([(iF(j-1), 1-p)] if j > 1 else []) + [(iF(j), -1.0)]:
                add(i, col, mu[j]*bF[j]*dg)
            # upr_{j-1}
            if j == 1:
                add(i, iL(1), -mu[0]*2*bL[0])
            else:
                add(i, iL(j), -mu[j-1]*bL[j-1]); add(i, iL(j-1), mu[j-1]*bL[j-1])
            if j < N:
                k = j+1  # dn_{k} = kap+(1-p)e_k
                add(i, iF(k-1), -mu[k]*(1-p)*bF[k]*(1-p)); add(i, iF(k), -mu[k]*(1-p)*bF[k]*(-1.0))
        i = 3*N+1
        for j in range(N+1): add(i, im(j), 1.0)
        return sp.csr_matrix((V, (R, C)), shape=(s.n, s.n))
    def newton(s, z, r, tol=1e-13, maxit=60, verbose=False):
        import scipy.sparse.linalg as spl
        hist = []
        for it in range(maxit):
            F = s.Phi(z, r); nf = np.abs(F).max()
            if verbose: print(it, nf)
            if nf < tol: return z, nf
            hist.append(nf)
            if len(hist) >= 3 and nf < 1e-11 and nf > 0.5*hist[-3]: return z, nf   # stagnated at rounding level
            dz = spl.spsolve(s.jac(z, r).tocsc(), -F)
            t = 1.0
            while t > 1e-4:
                zn = z + t*dz
                if np.abs(s.Phi(zn, r)).max() < (1-0.3*t)*nf: break
                t /= 2
            z = zn
        return z, np.abs(s.Phi(z, r)).max()
    def from_pi(s, r, init=None, N=None):
        """initial guess from the policy-iteration solver code/lf_solve.py (r>0)."""
        import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
        import lf_solve as LS
        R = LS.solve(r, s.p, lam=s.lam, sig=s.sig, kap=s.kap, eb=s.eb, c=s.c, N=s.N, quad=True, iters=6000, damp=0.3, init=init)
        V0 = R['L'][0]; a = r*V0
        z = np.concatenate([[a], R['L'][1:]-V0, R['F'][1:]-V0, R['mu']])
        return z, R

def grad_g(M, z):
    N, p = M.N, M.p; a, hL, hF, mu = M.split(z); yL, G, eta, e = M.policies(z)
    S = np.arange(1, N+1); w = (1-p)+p*S
    gr = np.zeros(M.n)
    gr[2*N+1+S] = np.log(M.lam)*(M.kap + e[S]*w)
    bF = M.dBR(G, M.modeF)
    coef = np.log(M.lam)*mu[S]*w*bF[S]          # d g / d G_s
    # G_s = (1-p)(hF_{s-1}-hF_s) - p hF_s
    for k in range(1, N+1):
        gr[N+k] += -coef[k-1]
        if k > 1: gr[N+k-1] += coef[k-1]*(1-p)
    return gr

def dgdr(M, z, r):
    import scipy.sparse.linalg as spl
    N = M.N; dr = np.zeros(M.n); dr[1:2*N+1] = z[1:2*N+1]
    dz = spl.spsolve(M.jac(z, r).tocsc(), -dr)
    return grad_g(M, z) @ dz
