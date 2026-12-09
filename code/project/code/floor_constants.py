# Floors of Theorem 4 (Theorem U) for quadratic cost, and their check on computed equilibria.
#  Part 1: the explicit floors of Theorem U: f(A), G(r,p), G#(p) for quadratic cost (c = 1 and c = 3).
#  Part 2: Lemma F, the max-principle bound and the Theorem U floor on 30 computed equilibria (N = 600).
# Quadratic cost C(e) = c e^2/2 on [0, eb]; lambda = 1.21, sigma = 4, kappa = 0.01, eb = 2.
import sys, numpy as np
from lf_solve import solve, profits
lam = 1.21; lnl = np.log(lam); kap = 0.01; eb = 2.0
S = 400   # profits() sets pi_{-s} = 0 beyond s = 300 (true values < 1e-27), so F_s = 0 and A_s = A_inf there
pl, pf = profits(lam, 4.0, S)            # pf[s] = pi_{-s}, pf[0] = pi_0; profits are exactly 0 beyond the cap
pi0, piinf, pfinf = pl[0], 1.0, 0.0       # pi_inf = 1 is an upper bound for every pi_s
dpi = np.r_[np.nan, pf[:-1] - pf[1:]]     # dpi[s] = pi_{-(s-1)} - pi_{-s}, s >= 1 (dpi[1] = pi_0 - pi_{-1})

def Cs(y, c):   # C^sharp
    y = np.asarray(y, float)
    return np.where(y <= 0, 0.0, np.where(y < c*eb, y*y/(2*c), eb*y - c*eb*eb/2))
def BR(y, c): return np.clip(np.asarray(y, float)/c, 0.0, eb)
def inv_inc(fun, target, hi=50.0):  # vectorised bisection for an increasing fun with fun(0) = 0
    t = np.asarray(target, float); lo = np.zeros_like(t); h = np.full_like(t, hi)
    for _ in range(64):
        m = 0.5*(lo + h); big = fun(m) >= t; h = np.where(big, m, h); lo = np.where(big, lo, m)
    return np.where(t <= 0, 0.0, lo)      # lower end: a lower bound for the root

def eta_low(r, c):  # Lemma 2: x_(r) root of (r+kap+eb) x + C#(x) = pi_1 - pi_0
    x = inv_inc(lambda y: (r + kap + eb)*y + Cs(y, c), pl[1] - pl[0]); return float(BR(x, c))
def Fs(r, p, c):    # Lemma F floors, s = 1..S
    a1 = r + kap + eb; a = a1/(1 - p)
    G = inv_inc(lambda y: a*y + Cs(y, c), dpi[1:]); G[0] = inv_inc(lambda y: a1*y + Cs(y, c), dpi[1])
    return BR(G, c)
def ystar(A, th, c):  # Proposition 1: C#(y) + th y = A
    return inv_inc(lambda y: Cs(y, c) + th*y, A)
def f_of_A(A, r, p, c, F=None):
    """lower bound for inf_s eta_{-s}, given A = rV0 - pi_{-inf}: inf_s max{F_s, A_s(Y)}; A may be an array"""
    A = np.atleast_1d(np.asarray(A, float)); th = r/p; kp = kap/(1 - p)
    Y = A - th*ystar(A, th, c)                     # = C#(G_inf), exactly
    tgt = Y[:, None] - (pf[1:] - pfinf)[None, :]
    As = BR(inv_inc(lambda y: Cs(y, c) + kp*y, tgt), c)
    if F is None: F = Fs(r, p, c)
    out = np.minimum(np.min(np.maximum(F[None, :], As), axis=1), As[:, -1])  # beyond s = S, A_s >= A_S
    return out if out.size > 1 else float(out[0])
def H(f, el): return 2*el*(kap + f)/(2*el + kap + f)
def Adev(r, p, c):
    e = np.linspace(0, eb, 200001)
    return float(np.max(((pi0 - pfinf)*(r + p*e) - eb*c*e*e/2)/(r + p*e + eb)))
def floor(r, p, c, nA=3000, A_lo=None):
    """rigorous-by-bracketing lower bound G(r,p) = lnl * min_{A in [A_dev, pi_inf]} max{H(f(A)), D(A)}"""
    th = r/p; el = eta_low(r, c); F = Fs(r, p, c); k = eb/(c*eb*eb/2)
    lo = Adev(r, p, c) if A_lo is None else A_lo
    grid = np.unique(np.r_[np.geomspace(lo, pi0, 150), np.linspace(lo, pi0, nA), np.linspace(pi0, piinf, 50)])
    fs = np.atleast_1d(f_of_A(grid[:-1], r, p, c, F))
    best = np.inf; arg = None
    for i in range(len(grid) - 1):
        a0, a1, f0 = grid[i], grid[i+1], fs[i]       # on [a0, a1]: f(A) >= f0, A <= a1, pi_inf - A <= pi_inf - a0
        rv0 = a0 + pfinf
        D = k*(pi0 - (a1 + pfinf) - (th*(piinf - rv0)/(2*(th + f0)) if th > 0 else 0.0))
        v = max(H(f0, el), D)
        if v < best: best, arg = v, (a0, f0, H(f0, el), D)
    return lnl*best, arg, el

def gsharp(rbar, p, c, nA=10000):
    """G#_{rbar}(p) = lnl inf_{B>0} max{H_rbar(f~(B)), (eb/C(eb))(pi0 - pi_{-inf} - B)}, f~ uses F_s(rbar,p) and theta = 0"""
    el = eta_low(rbar, c); F = Fs(rbar, p, c); k = eb/(c*eb*eb/2)
    grid = np.unique(np.r_[np.geomspace(1e-14, pi0, 300), np.linspace(1e-14, pi0 - pfinf, nA)])
    fs = np.atleast_1d(f_of_A(grid[:-1], 1e-300, p, c, F))   # theta ~ 0: Y = B
    lo = [max(H(fs[i], el), k*(pi0 - pfinf - grid[i+1])) for i in range(len(grid) - 1)]
    i = int(np.argmin(lo)); return lnl*lo[i], grid[i], fs[i]

if __name__ == '__main__' and 'part2' not in sys.argv:
    print(f"lnl={lnl:.5f}  kappa*lnl={kap*lnl:.5f}  pi_0={pi0}  pi_1={pl[1]:.5f}", flush=True)
    for c in [1.0, 3.0]:
        print(f"--- c = {c}: eta_low(r=0) = {eta_low(0.0, c):.5f}; Lemma F floors F_1..F_6 at r=0,p=0.05:",
              np.round(Fs(0.0, 0.05, c)[:6], 5), flush=True)
        for p in [1e-9, 0.002, 0.005, 0.02, 0.05]:
            for rbar in [0.0, 1e-4]:
                Gs, B, f = gsharp(rbar, p, c)
                print(f"  G#_rbar(p={p:g}), rbar={rbar:g}: {Gs:.5f} (= {Gs/(kap*lnl):.2f} x kappa lnl); crossing B={B:.4f}, f={f:.4f}", flush=True)
        for p in [0.05, 0.02, 0.005, 0.002]:
            lo_, hi_ = -16.0, -4.0
            for _ in range(16):
                m = 0.5*(lo_ + hi_); ok = floor(10**m*p, p, c, nA=1000)[0] > kap*lnl
                lo_, hi_ = (m, hi_) if ok else (lo_, m)
            th1 = 10**lo_
            print(f"  p={p}: A_dev(0,p)={Adev(0, p, c):.3e}  f(A_dev)={f_of_A(Adev(0,p,c), 1e-300, p, c):.3e}  "
                  f"G(r,p) > kappa lnl for theta <= {th1:.3e}, i.e. r <= {th1*p:.3e} = {th1/p**2:.3e} p^3;  "
                  f"G at theta=1e-3: {floor(1e-3*p, p, c, nA=1000)[0]:.5f}", flush=True)

if 'part2' in sys.argv:
    print("Part 2: Lemma F slack, eta_{-s} >= max(F_s, A_s), max principle, Theorem U floor, on computed MPEs")
    worst = dict(LF=np.inf, eff=np.inf, MP=np.inf, U=np.inf)
    for c in [1.0, 3.0]:
        for p in [0.05, 0.02, 0.005]:
            init = None
            for th in [4, 1, 0.25, 1/16, 1/256]:
                r = th*p; N = 600
                R = solve(r, p, eb=eb, c=c, N=N, quad=True, init=init, iters=8000); init = (R['eL'], R['eF'])
                L, Fv, eL, eF, mu = R['L'], R['F'], R['eL'], R['eF'], R['mu']; V0 = L[0]
                plN, pfN = profits(lam, 4.0, N)
                s = np.arange(1, N - 50)
                Delta = np.r_[0, Fv[:-1] - Fv[1:]]; D = V0 - Fv; G = (1 - p)*Delta + p*D; G[1] = D[1]
                dp = np.r_[np.nan, pfN[:-1] - pfN[1:]]
                lf = ((r + kap + eb)*Delta[s] + Cs(G[s], c) - dp[s]).min()
                FF = Fs(r, p, c)[:N - 51]
                A = r*V0 - pfN[-1]
                fA = f_of_A(A, r, p, c)
                f_act = eF[1:N - 50].min()
                eff = f_act - fA
                M = (L[1:N - 50] - V0).max(); mp = th*(1.0 - r*V0)/(th + f_act) - r*M
                Gv, arg, el = floor(r, p, c)
                worst['LF'] = min(worst['LF'], lf); worst['eff'] = min(worst['eff'], eff)
                worst['MP'] = min(worst['MP'], mp); worst['U'] = min(worst['U'], R['g'] - Gv)
                print(f"c={c} p={p} th={th:.4f} d={R['d']:.0e} LemmaF slack={lf:.2e} min eta_-s={f_act:.4f} >= f(A)={fA:.4f}"
                      f"  rM={r*M:.4f} <= {th*(1-r*V0)/(th+f_act):.4f}  g={R['g']:.4f} >= G(r,p)={Gv:.5f}", flush=True)
    print("worst margins:", {k: f"{v:.2e}" for k, v in worst.items()})
