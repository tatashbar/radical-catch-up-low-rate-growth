# Fast float solver for the M-truncated chain (values by sparse Newton, vectorised; masses by a sparse solve).
# Used only to produce predictors (approximate solutions); every claim is checked afterwards in interval arithmetic.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from infmodel import profits_float

class Fast:
    def __init__(s, M, p, lam=1.21, sig=4.0, kap=0.01, c=1.0, eb=2.0):
        s.M, s.p, s.kap, s.c, s.eb, s.lam = M, p, kap, c, eb, lam
        s.pl, s.pf = profits_float(lam, sig, M)
        s.modeL = np.zeros(M+1, int); s.modeF = np.zeros(M+1, int)   # forced pieces (index s), as in t3core
    def resize(s, M):
        modeL, modeF = s.modeL, s.modeF
        s.__init__(M, s.p, s.lam, 4.0, s.kap, s.c, s.eb)
        k = min(len(modeL), M+1); s.modeL[:k] = modeL[:k]; s.modeF[:k] = modeF[:k]
    def _br(s, y, mode):
        out = np.clip(y/s.c, 0.0, s.eb); d = ((y > 0) & (y < s.c*s.eb))/s.c
        out = np.where(mode == 1, y/s.c, np.where(mode == 2, s.eb, np.where(mode == 3, 0.0, out)))
        d = np.where(mode == 1, 1/s.c, np.where(mode >= 2, 0.0, d))
        cs = np.where(y <= 0, 0.0, np.where(y >= s.c*s.eb, s.eb*y - s.c*s.eb**2/2, y*y/(2*s.c)))
        cs = np.where(mode == 1, y*y/(2*s.c), np.where(mode == 2, s.eb*y - s.c*s.eb**2/2, np.where(mode == 3, 0.0, cs)))
        return out, d, cs
    def parts(s, v):
        M = s.M; a = v[0]
        x = np.concatenate([[0.0], v[1:M+1]]); y = np.concatenate([[0.0], v[M+1:2*M+1]])
        return a, x, y
    def pol(s, v):
        M, p = s.M, s.p; a, x, y = s.parts(v)
        yL = np.zeros(M+1); yL[:M] = x[1:] - x[:M]
        G = np.zeros(M+1); G[1:] = (1-p)*y[:M] - y[1:]
        eta, bL, csL = s._br(yL, s.modeL); eta[M] = 0; bL[M] = 0; csL[M] = 0
        e, bF, csF = s._br(G, s.modeF); e[0] = 0; bF[0] = 0; csF[0] = 0
        return a, x, y, yL, G, eta, bL, csL, e, bF, csF
    def F(s, v, r):
        M, p, kap = s.M, s.p, s.kap
        a, x, y, yL, G, eta, bL, csL, e, bF, csF = s.pol(v)
        S = np.arange(1, M+1); out = np.zeros(2*M+1)
        out[0] = a - s.pl[0] - csL[0] - eta[0]*y[1]
        xn = np.append(x[2:], x[M]); yn = np.append(y[2:], y[M])
        out[1:M+1] = a + r*x[S] - s.pl[S] - csL[S] - (kap+(1-p)*e[S])*(x[S-1]-x[S]) + p*e[S]*x[S]
        out[M+1:] = a + r*y[S] - s.pf[S] - eta[S]*(yn - y[S]) - kap*(y[S-1]-y[S]) - csF[S]
        return out
    def J(s, v, r):
        M, p, kap = s.M, s.p, s.kap
        a, x, y, yL, G, eta, bL, csL, e, bF, csF = s.pol(v)
        R, C, V = [], [], []
        def add(i, j, w): 
            i, j, w = np.broadcast_arrays(np.atleast_1d(i), np.atleast_1d(j), np.atleast_1d(w)); R.append(i); C.append(j); V.append(w)
        iL = lambda k: k; iF = lambda k: M+k
        add(0, 0, 1.0); add(0, iL(1), -eta[0] - bL[0]*y[1]); add(0, iF(1), -eta[0])
        S = np.arange(1, M+1); Sn = np.arange(1, M); S2 = np.arange(2, M+1)
        Q = x[S] - (1-p)*x[S-1]      # d/de of leader row
        add(S, 0, 1.0)
        add(S, iL(S), r + kap + e[S] + eta[S])          # eta[M]=0
        add(Sn, iL(Sn+1), -eta[Sn])
        add(S2, iL(S2-1), -(kap+(1-p)*e[S2]))
        add(S2, iF(S2-1), Q[S2-1]*bF[S2]*(1-p)); add(S, iF(S), -Q*bF[S])
        # follower rows
        add(iF(S), 0, 1.0)
        add(iF(S), iF(S), r + kap + eta[S] + e[S])
        add(iF(Sn), iF(Sn+1), -eta[Sn])
        add(iF(S2), iF(S2-1), -(kap + (1-p)*e[S2]))
        dF = y[Sn+1] - y[Sn]
        add(iF(Sn), iL(Sn+1), -bL[Sn]*dF); add(iF(Sn), iL(Sn), bL[Sn]*dF)
        R = np.concatenate(R); C = np.concatenate(C); V = np.concatenate(V).astype(float)
        return sp.csc_matrix((V, (R, C)), shape=(2*M+1, 2*M+1))
    def newton(s, v, r, tol=1e-12, maxit=60):
        hist = []
        for it in range(maxit):
            Fv = s.F(v, r); nf = np.abs(Fv).max()
            if nf < tol: return v, nf
            hist.append(nf)
            if len(hist) >= 3 and nf < 1e-10 and nf > 0.5*hist[-3]: return v, nf
            dv = spl.spsolve(s.J(v, r), -Fv)
            t = 1.0
            while t > 1e-4:
                vn = v + t*dv
                if np.abs(s.F(vn, r)).max() < (1-0.3*t)*nf: break
                t /= 2
            v = vn
        return v, np.abs(s.F(v, r)).max()
    def mass(s, v):
        """stationary distribution of the M-truncated chain for the efforts at v."""
        M, p, kap = s.M, s.p, s.kap
        a, x, y, yL, G, eta, bL, csL, e, bF, csF = s.pol(v)
        R, C, V = [], [], []
        j = np.arange(1, M+1)
        outr = eta[j] + kap + e[j]
        upr = np.concatenate([[2*eta[0]], eta[1:M]])
        R += [j-1, j-1]; C += [j, j-1]; V += [outr, -upr]
        jn = np.arange(1, M); R.append(jn-1); C.append(jn+1); V.append(-(kap+(1-p)*e[jn+1]))
        R.append(np.full(M+1, M)); C.append(np.arange(M+1)); V.append(np.ones(M+1))
        A = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(M+1, M+1))
        b = np.zeros(M+1); b[M] = 1.0
        return spl.spsolve(A, b)
    def growth(s, v, mu):
        M, p = s.M, s.p; a, x, y, yL, G, eta, bL, csL, e, bF, csF = s.pol(v)
        S = np.arange(1, M+1)
        return np.log(s.lam)*np.sum(mu[S]*(s.kap + e[S]*((1-p)+p*S)))

def from_z(zN, N, M, tail=None):
    """value vector for M from an N-chain z (relative-value form of t3core) and an optional tail guess."""
    a = zN[0]; hL = zN[1:N+1]; hF = zN[N+1:2*N+1]
    if tail is not None and len(tail[0]) >= M-N: tl, tf = tail[0][:M-N], tail[1][:M-N]
    else:
        tl = np.full(M-N, hL[-1]); tf = np.full(M-N, hF[-1])
    return np.concatenate([[a], hL, tl, hF, tf])

def to_z(v, mu, N, M):
    a = v[0]; x = v[1:M+1]; y = v[M+1:2*M+1]
    return np.concatenate([[a], x[:N], y[:N], mu[:N+1]]), (x[N:].copy(), y[N:].copy())
