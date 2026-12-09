# Proposition X' band certified on whole intervals of d1.
# On each S-interval I_m = [a_m, a_{m+1}) the racing count S(d1) = m is constant, so A', W_bar, g0, n*, K and y do not
# depend on d1; the slope h(d1) = (1-p)^(d1/g0+1) (d1 + (1+A) m/2) is increasing in d1 while d1 + (1+A)m/2 < g0/|ln(1-p)|.
# Hence (H_K') at one point of I_m, at a fixed tau, gives it on the rest of I_m, and the conclusion excludes
# every d1 in that part of I_m below y/sqrt(p).
import numpy as np, contextlib, io, glob
from lf_solve import profits
with contextlib.redirect_stdout(io.StringIO()):
    from band_on_runs import nstar, Kslope, Ginf
eb = 2.0; bFb = 1.5
pl, pf = profits(1.21, 4.0, 6000); DPI = pf - pf[-1]
def dbad(p):
    xmin = np.roots([0.5, p + eb, -(pl[1] - pl[0])]).real.max(); return eb/2 + (pl[0] - pf.min())/xmin
def a(m, p):  # S(d1) >= m  iff  d1 >= a(m)   (the binding s is s = m)
    return 0.0 if m == 0 else (eb/(1 - p) + (m - 1)*bFb)/(1 - p)**(m - 1)
TAUS = np.linspace(0.02, 0.999, 500)
def consts(m, A, th, p):
    """For S = m: list of (g0, K, y) over admissible tau (independent of d1)."""
    A1 = A - DPI[m + 1]; out = []
    for tau in TAUS:
        Wb = tau*Ginf(A1, th); g0 = 0.919 - (1 + th/2)*Wb
        if g0 <= 0: break
        if A1 <= th*Wb: continue
        Gh, n = nstar(A1, th, Wb)
        if n is None: continue
        K = Kslope(A, th, Gh, n, p); rhs = Wb - 2*p*n/(1 - p)
        if rhs <= 0: continue
        y = (-np.sqrt(p) + np.sqrt(p + 4*rhs/g0))*g0/2
        out.append((g0, K, y))
    return out
def h(d1, m, A, g0, p): return (1 - p)**(d1/g0 + 1)*(d1 + (1 + A)*m/2)
def band(A, th, p, tol=1e-12):
    """Certified excluded band [lo, hi): every real d1 in it is impossible. Walks S-intervals upward from d_bad."""
    db = dbad(p); m = 0
    while a(m + 1, p) <= db: m += 1
    lo = None; hi = None
    while True:
        L, R = max(a(m, p), db*(1 + 1e-12)), a(m + 1, p)
        pieces = []   # certified parts [s0, e) of I_m, one per admissible tau
        for g0, K, y in consts(m, A, th, p):
            if R + (1 + A)*m/2 >= g0/abs(np.log1p(-p)): continue        # outside the monotone range
            if h(R, m, A, g0, p) < K*(1 + tol): continue                # fails even at the right end
            if h(L, m, A, g0, p) >= K*(1 + tol): s0 = L
            else:                                                        # least d1 in I_m with h >= K (h increasing)
                u, v = L, R
                for _ in range(200):
                    w = (u + v)/2
                    (u, v) = (w, v) if h(w, m, A, g0, p) < K*(1 + tol) else (u, w)
                s0 = v
            e = min(R, y/np.sqrt(p))
            if e > s0: pieces.append((s0, e))
        pieces.sort(); merged = []
        for s0, e in pieces:                                             # union over tau
            if merged and s0 <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], e)
            else: merged.append([s0, e])
        if lo is None:
            if merged: lo, hi = merged[0]
        else:
            cont = [iv for iv in merged if iv[0] <= hi*(1 + 1e-12)]
            if not cont: break                                           # gap: the band ends at hi
            hi = max(hi, max(iv[1] for iv in cont))
        if lo is not None and hi < R: break                              # y/sqrt(p) reached inside I_m
        m += 1
        if a(m, p) > 3/np.sqrt(p): break
    return lo, hi, m
if __name__ == '__main__':
    print("A. Band certified on whole intervals at p = 1e-6: every real d1 in [lo, hi) is excluded")
    p = 1e-6
    for A in (0.05, 0.1, 0.2):
        for th in (1/16, 1/4, 1.0):
            lo, hi, m = band(A, th, p)
            print(f'  A={A:.2f} th={th:.4f}: d1 not in [{lo:.2f}, {hi:.1f}) = [{lo:.2f}, {np.sqrt(p)*hi:.3f}/sqrt(p)); A*d_lo = {A*lo:.2f}; last S-interval used m={m}')
    print("\nB. Band certified on whole intervals on the k = 0, c = 1 runs (inputs: the run's A, theta, p)")
    for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
        d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap']); c = float(d['c'])
        if c != 1 or kap != 0 or p > 1e-4: continue
        th = r/p; L, F = d['L'], d['F']; _, pf_ = profits(1.21, 4.0, len(L) - 1); A = r*L[0] - pf_.min()
        lo, hi, m = band(A, th, p)
        print(f'  th={th:.4f} p={p:.1e} A={A:.4f}: d1 not in [{lo:.2f}, {hi:.1f}) = [{lo:.2f}, {np.sqrt(p)*hi:.3f}/sqrt(p)); actual d1 = {F[0]-F[1]:.1f}')

def t2_floor(xi, p):
    """Corollary T2 (small_p_threshold.py, Part 2) at one p: floor on growth under sqrt(p) d1 >= xi, or None if its conditions fail."""
    import sys
    src = open('small_p_threshold.py').read(); src = src[:src.index('    gl = min(')]
    old = sys.argv; sys.argv = ['small_p_threshold.py', 'part2']; ns = {'__name__': 'small_p_threshold'}
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, 'small_p_threshold.py', 'exec'), ns)
    finally: sys.argv = old
    q = ns['parts'](xi, p)
    return (ns['floor_of'](q['Glo']), q) if q['ok'] else (None, q)
if __name__ == '__main__':
    print("\nC. Dichotomy at p = 1e-6: every MPE with the given A has d1 < d_lo, or growth >= the Corollary T2 floor at xi = the band's top")
    p = 1e-6
    for A in (0.05, 0.1, 0.2):
        for th in (1/16, 1/4, 1.0):
            lo, hi, m = band(A, th, p); xi = np.sqrt(p)*hi*(1 - 1e-9)
            fl, q = t2_floor(xi, p)
            print(f'  A={A:.2f} th={th:.4f}: d1 < {lo:.2f}, or sqrt(p) d1 >= {xi:.3f} and growth >= ' + (f'{fl:.5f}' if fl is not None else f'(T2 conditions fail: S={q["S"]}, s1={q["s1"]})'))

# ---------------------------------------------------------------------------------------------------------------
# D. The band on a box. Fix W_bar (not tau). Every constant of Proposition X' is then monotone:
#   in A (A' up: n* down, K down, y up, slope up), in theta (theta down: n* down, K down, g0 up, y up),
#   in p (p down: K down, y up, S(d1) up, d_bad down, slope up), and in d1 (slope up inside an S-interval; at a
#   breakpoint S rises, so the slope jumps up and A' rises).
# So, for one W_bar, the set of d1 where (H_K') holds is an up-set, and the worst case of the box is
#   (A, theta, p) = (A_min, theta_max, p1). Evaluating there gives a band valid for all A >= A_min, theta <= theta_max, p <= p1.
def dstar(Wb, Amin, thmax, p, mmax=100000):
    """Least d1 > d_bad with (H_K') at (Amin, thmax, p) for this W_bar, and the certified y there; None if none."""
    db = dbad(p); m = 0
    while a(m + 1, p) <= db: m += 1
    g0 = 0.919 - (1 + thmax/2)*Wb
    if g0 <= 0: return None
    while m < mmax:
        A1 = Amin - DPI[min(m + 1, len(DPI) - 1)]
        L, R = max(a(m, p), db*(1 + 1e-12)), a(m + 1, p)
        if R + (1 + Amin)*m/2 >= g0/abs(np.log1p(-p)): return None
        if A1 > thmax*Wb and Wb < Ginf(A1, thmax):
            Gh, n = nstar(A1, thmax, Wb)
            if n is not None:
                K = Kslope(Amin, thmax, Gh, n, p); rhs = Wb - 2*p*n/(1 - p)
                if rhs > 0 and h(R, m, Amin, g0, p) >= K*(1 + 1e-12):
                    if h(L, m, Amin, g0, p) >= K*(1 + 1e-12): s0 = L
                    else:
                        u, v = L, R
                        for _ in range(200):
                            w = (u + v)/2
                            (u, v) = (w, v) if h(w, m, Amin, g0, p) < K*(1 + 1e-12) else (u, w)
                        s0 = v
                    y = (-np.sqrt(p) + np.sqrt(p + 4*rhs/g0))*g0/2
                    return s0, y
        m += 1
    return None
def band_box(Amin, thmax, p1, nW=400):
    Wmax = Ginf(Amin, thmax); out = []
    for Wb in np.linspace(Wmax/nW, Wmax*(1 - 1/nW), nW):
        r_ = dstar(Wb, Amin, thmax, p1)
        if r_ is not None and r_[1]/np.sqrt(p1) > r_[0]: out.append((r_[0], r_[1]/np.sqrt(p1), Wb))
    if not out: return None
    out.sort(); lo, hi = out[0][0], out[0][1]
    for s0, e, _ in out[1:]:
        if s0 <= hi: hi = max(hi, e)
        else: break
    return lo, hi*np.sqrt(p1)      # band [lo, xi/sqrt(p)) for every p <= p1
def t2_p0(xi):
    import sys
    src = open('small_p_threshold.py').read(); src = src[:src.index('    gl = min(')]
    old = sys.argv; sys.argv = ['small_p_threshold.py', 'part2']; ns = {'__name__': 'small_p_threshold'}
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, 'small_p_threshold.py', 'exec'), ns)
    finally: sys.argv = old
    lo, hi = 1e-14, 0.25
    if not ns['parts'](xi, lo)['ok']: return None, None
    for _ in range(200):
        mid = np.sqrt(lo*hi)
        (lo, hi) = (mid, hi) if ns['parts'](xi, mid)['ok'] else (lo, mid)
    return lo, ns['floor_of'](ns['parts'](xi, lo)['Glo'])
if __name__ == '__main__':
    print("\nD. Band on a box: valid for every A >= A_min, every theta <= theta_max, every p <= p1 (fixed-W_bar version)")
    for p1 in (1e-5, 1e-6, 1e-7, 1e-8):
        for Amin in (0.05, 0.1, 0.2):
            for thmax in (1/16, 1/4, 1.0):
                b = band_box(Amin, thmax, p1)
                if b is None: print(f'  p1={p1:.0e} A_min={Amin:.2f} th_max={thmax:.4f}: nothing certified'); continue
                lo, xi = b; p0, fl = t2_p0(xi*(1 - 1e-9))
                print(f'  p1={p1:.0e} A_min={Amin:.2f} th_max={thmax:.4f}: d1 not in [{lo:.2f}, {xi:.3f}/sqrt(p)); A_min*d_lo={Amin*lo:.2f}; '
                      f'Corollary T2 at xi={xi:.3f}: p0={p0:.2e}, uniform floor {fl:.5f} for p <= p0')
