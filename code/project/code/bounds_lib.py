# Functions shared by racing_width.py and small_p_threshold.py: cost, best response, inverse of an increasing map, floors.
import numpy as np
eb = 2.0
def Csh(y, c): y = np.maximum(y, 0); return np.where(y < c*eb, y*y/(2*c), eb*y - c*eb*eb/2)
def BR(y, c): return np.clip(y/c, 0, eb)
def inv_inc(fun, t, hi=50.0):
    t = np.asarray(t, float); lo = np.zeros_like(t); h = np.full_like(t, hi)
    for _ in range(80):
        m = 0.5*(lo + h); big = fun(m) >= t; h = np.where(big, m, h); lo = np.where(big, lo, m)
    return np.where(t <= 0, 0.0, lo)
def lemmaF(pf, r, p, kap, c):          # Lemma F floors F_s, s = 1..len(pf)-1
    dp = pf[:-1] - pf[1:]; a1 = r + kap + eb; a = a1/(1 - p)
    G = inv_inc(lambda y: a*y + Csh(y, c), dp); G[0] = inv_inc(lambda y: a1*y + Csh(y, c), dp[:1])[0]
    return BR(G, c)
def eta_low(pl, r, kap, c):            # Lemma 2 tie floor
    x = inv_inc(lambda y: (r + kap + eb)*y + Csh(y, c), np.array([pl[1] - pl[0]]))[0]; return float(BR(x, c))
def yA(A, th, c):                      # C#(y) + th y = A
    return float(inv_inc(lambda y: Csh(y, c) + th*y, np.array([A]))[0])
def Ghi(Y, th, kap, p, dpi, c):
    kp = max(kap - (1 - p)*th, 0.0)/(1 - p)
    out = np.zeros_like(dpi)
    ok = th*Y - dpi > 0
    # Phi is concave on [0, c eb] and Phi(Y) = -kp Y - dpi <= 0; bisection on [0, Y] for the last sign change from + to -
    lo = np.zeros_like(dpi); hi = np.full_like(dpi, Y)
    Phi = lambda G: (th + BR(G, c))*(Y - G) - kp*G - dpi
    # find the maximiser first (grid), then bisect on [argmax, Y]
    grid = np.linspace(0, Y, 401)[:, None]; vals = Phi(grid); am = grid[np.argmax(vals, axis=0), 0]
    lo = am.copy(); hi = np.full_like(dpi, Y)
    for _ in range(80):
        m = 0.5*(lo + hi); pos = Phi(m) > 0; lo = np.where(pos, m, lo); hi = np.where(pos, hi, m)
    return np.where(ok, lo, 0.0)
