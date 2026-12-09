# Float solver for the M-truncated chain used as a proxy (predictor) for the infinite chain.
# Profits: exact formula for s < 1000; for s >= 1000 the float values 1 and 0 (true deviations < 1e-60).
import numpy as np, t3core as T
from scipy.optimize import brentq

_PCACHE = {}
def profits_float(lam, sig, M):
    key = (lam, sig)
    if key not in _PCACHE or len(_PCACHE[key][0]) < M+1:
        S = max(M, 1200)
        pl = np.ones(S+1); pf = np.zeros(S+1)
        for s in range(min(S, 999)+1):
            if s == 0: rho = 1.0
            else:
                q = lam**(-s)
                g = lambda x: x**sig - q*(sig*x**(sig-1)+1)/(sig+x**(sig-1))
                rho = brentq(g, 1e-300, 1.0, xtol=1e-300, rtol=1e-15, maxiter=500)
            x = rho**(1-sig); pl[s] = x/(sig+x); pf[s] = 1/(sig*x+1)
        _PCACHE[key] = (pl, pf)
    pl, pf = _PCACHE[key]
    return pl[:M+1].copy(), pf[:M+1].copy()

class MModel(T.Model):
    """t3core.Model on gaps 0..M with float profits that do not underflow."""
    def __init__(s, M, p, lam=1.21, sig=4.0, kap=0.01, c=1.0, eb=2.0):
        s.N, s.p, s.lam, s.sig, s.kap, s.c, s.eb = M, p, lam, sig, kap, c, eb
        s.pl, s.pf = profits_float(lam, sig, M)
        s.n = 3*M+2
        s.modeL = np.zeros(M+1, int); s.modeF = np.zeros(M+1, int)

def extend(zN, N, M, zt=None):
    """embed an N-chain vector into an M-chain vector (tail: constant continuation of values, zero mass)."""
    a = zN[0]; hL = zN[1:N+1]; hF = zN[N+1:2*N+1]; mu = zN[2*N+1:]
    if zt is not None and len(zt[0]) >= M-N:
        tl, tf = zt[0][:M-N], zt[1][:M-N]
    else:
        tl = np.full(M-N, hL[-1]); tf = np.full(M-N, hF[-1])
    return np.concatenate([[a], hL, tl, hF, tf, mu, np.zeros(M-N)])

def restrict(zM, N, M):
    a = zM[0]; hL = zM[1:M+1]; hF = zM[M+1:2*M+1]; mu = zM[2*M+1:]
    return np.concatenate([[a], hL[:N], hF[:N], mu[:N+1]]), (hL[N:].copy(), hF[N:].copy(), mu[N+1:].copy())

def tail_length_needed(zM, N, M, tol=1e-15):
    """smallest M' such that leader increments and follower decrements are below tol*scale beyond M'."""
    a = zM[0]; hL = zM[1:M+1]; hF = zM[M+1:2*M+1]
    dL = np.abs(np.diff(hL)); dF = np.abs(np.diff(hF))
    big = np.nonzero((dL > tol*max(1, np.abs(hL).max())) | (dF > tol*max(1, np.abs(hF).max())))[0]
    return (big.max()+2 if big.size else N+1)
