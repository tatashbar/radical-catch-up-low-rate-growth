# Limit free-boundary problem for the kappa ~ k sqrt(p), r = theta p layer.
# Scaled variables: x = s sqrt(p), ell = p L, f = p F, v = p V0 (so r L = theta ell, r V0 = theta v).
# Racing region 0 < x < xs: both firms at the cap eb.
#   theta ell = 1 - C(eb) + eb ell'' - k ell' + eb (v - ell)
#   theta f   = 0 - C(eb) + eb f''   - k f'   + eb (v - f)
# Tie: ell(0) = f(0) = v, ell'(0) + f'(0) = 0.
# Plateau x >= xs (frozen, both efforts e): theta f_inf = Csharp(v - f_inf), e = BR(v - f_inf),
#   (theta + e) ell_inf = 1 - C(e) + e v.   Boundary: ell(xs) = ell_inf, f(xs) = f_inf, f'(xs) = 0 (follower smooth fit).
# Distribution (time tau = p t): density m on (0, xs), atom M at xs.
#   eb m'' + k m' - eb m = 0,  m(xs) = 0,  reflecting at 0 with injection of all resets,
#   e M = outflux at xs = -eb m'(xs),  int m + M = 1.  Growth g / ln lam = eb int m + e M.
import numpy as np
from scipy.optimize import fsolve, brentq
lam = 1.21; lnl = np.log(lam); eb = 2.0
def model(theta, k, c=1.0, guess=(None, None)):
    C = lambda e: c*e*e/2
    Cs = lambda y: y*y/(2*c) if y < c*eb else eb*y - C(eb)
    BR = lambda y: min(max(y/c, 0.0), eb)
    a = theta + eb
    rp = (k + np.sqrt(k*k + 4*eb*a))/(2*eb); rm = (k - np.sqrt(k*k + 4*eb*a))/(2*eb)
    def plateau(v):
        # theta f = Csharp(v - f): solve for y = v - f in [0, v]
        h = lambda y: theta*(v - y) - Cs(y)
        y = brentq(h, 0.0, max(v, 1e-12)) if v > 0 else 0.0
        e = BR(y); finf = v - y; linf = (1 - C(e) + e*v)/(theta + e)
        return finf, linf, e
    def sol(v, xs):
        finf, linf, e = plateau(v)
        # f = fp + B1 e^{rp x} + B2 e^{rm x}; f(0) = v; f'(xs) = 0
        fp = (-C(eb) + eb*v)/a; lp = (1 - C(eb) + eb*v)/a
        M = np.array([[1, 1], [rp*np.exp(rp*xs), rm*np.exp(rm*xs)]])
        B = np.linalg.solve(M, [v - fp, 0.0])
        Mx = np.array([[1, 1], [np.exp(rp*xs), np.exp(rm*xs)]])
        A = np.linalg.solve(Mx, [v - lp, linf - lp])
        return finf, linf, e, fp, lp, A, B
    def res(z):
        v, xs = z
        finf, linf, e, fp, lp, A, B = sol(v, xs)
        fxs = fp + B[0]*np.exp(rp*xs) + B[1]*np.exp(rm*xs)
        dl0 = A[0]*rp + A[1]*rm; df0 = B[0]*rp + B[1]*rm
        return [fxs - finf, dl0 + df0]
    best = None
    for v0 in ([guess[0]] if guess[0] else []) + list(np.linspace(0.05, 3.0, 12)/max(theta, 1e-3)*0.1):
        for x0 in ([guess[1]] if guess[1] else []) + [0.3, 0.6, 1.0, 1.5]:
            try:
                z, info, ier, msg = fsolve(res, [v0, x0], full_output=True)
            except Exception:
                continue
            if ier == 1 and z[0] > 0 and z[1] > 0 and np.max(np.abs(res(z))) < 1e-10:
                best = z; break
        if best is not None: break
    if best is None: return None
    v, xs = best
    finf, linf, e, fp, lp, A, B = sol(v, xs)
    xx = np.linspace(0, xs, 2001)
    ell = lp + A[0]*np.exp(rp*xx) + A[1]*np.exp(rm*xx); f = fp + B[0]*np.exp(rp*xx) + B[1]*np.exp(rm*xx)
    dl = A[0]*rp*np.exp(rp*xx) + A[1]*rm*np.exp(rm*xx); df = B[0]*rp*np.exp(rp*xx) + B[1]*rm*np.exp(rm*xx)
    # distribution: eb m'' + k m' - eb m = 0 -> roots q
    qp = (-k + np.sqrt(k*k + 4*eb*eb))/(2*eb); qm = (-k - np.sqrt(k*k + 4*eb*eb))/(2*eb)
    # m = D1 e^{qp x} + D2 e^{qm x}, m(xs) = 0 -> m = D (e^{qp (x-xs)} - e^{qm (x-xs)})
    mshape = lambda x: np.exp(qp*(x - xs)) - np.exp(qm*(x - xs))
    Im = (1 - np.exp(-qp*xs))/qp - (1 - np.exp(-qm*xs))/qm     # int_0^xs mshape
    dm = qp - qm                                               # mshape'(xs)
    # e M = -eb m'(xs) = -eb D dm ; mass: D Im + M = 1  (D < 0 since m > 0 requires mshape < 0 on (0,xs) as qp>0>qm)
    D = 1.0/(Im - eb*dm/e)
    M = -eb*D*dm/e
    massrace = D*Im
    g = lnl*(eb*massrace + e*M)
    return dict(v=v, rV0=theta*v, xs=xs, finf=finf, linf=linf, e=e, mass_race=massrace, atom=M, g=g,
                mono=(dl.min() >= -1e-9, df.max() <= 1e-9), ell=ell, f=f, xx=xx)
if __name__ == '__main__':
    for th, k in [(1, 4.47), (1, 4.24), (1, 2.45), (1, 2.58), (1/16, 0.0), (1/256, 0.0), (1, 0.0), (1, 42.4), (1, 13.4), (1, 7.75), (1/16, 4.47)]:
        R = model(th, k)
        if R is None: print(th, k, 'no solution found'); continue
        print(f"theta={th:.4f} k={k:5.2f}: rV0={R['rV0']:.4f} x*={R['xs']:.3f} r*ell_inf={th*R['linf']:.4f} r*f_inf={th*R['finf']:.4f} "
              f"e={R['e']:.3f} race mass={R['mass_race']:.4f} atom={R['atom']:.4f} g={R['g']:.4f} monotone(l,f)={R['mono']}")
