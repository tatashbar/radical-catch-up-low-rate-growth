# Lemma X' constants and Propositions X' and Y on the stored runs.
# A: Lemma X' constants (quadratic iteration, affine leader recursion) against those of Lemma X.
# B: Proposition X' at finite p on the k = 0, c = 1 runs, using only (d1, A, theta, p) as hypotheses.
# C: run statistics per theta.
# D: Proposition Y (D1 => lower bound on A) on the runs.
import glob, numpy as np
from lf_solve import profits
eb = 2.0; Cb = 2.0; Dinf = 1.0; bFb = 1.5
def Ginf(A, th): return np.sqrt(th*th + 2*A) - th
def nstar(A1, th, Wb):
    if A1 - th*Wb <= 0: return None, None
    Gh = np.sqrt(2*(A1 - th*Wb)); g = 2.0
    for n in range(1, 2000):
        g = Wb*(1 + th/2) - A1/2 + g*g/4
        if g < Gh: return Gh, n
    return Gh, None
def Kslope(A, th, Gh, n, p):
    a = Gh*(1 - p)/2; b = (1 + A)/2; R = (Cb + Dinf - A)/(Gh*(1 - p))
    return max((R - b*(1 - a**j)/(1 - a))/a**j for j in range(n))
def Kold(A1, th, Wb, p):
    Gh = np.sqrt(2*(A1 - th*Wb)); gam = min(Gh - Wb, 1 + A1/2 - (2 + th)*Wb/2); n = int(np.floor((2 - Gh)/gam)) + 2
    return n, (Cb + Dinf)/(Gh*(1 - p))*(eb/(Gh*(1 - p)))**(n - 1)
pl, pf = profits(1.21, 4.0, 6000); DPI = pf - pf[-1]
print('A. Lemma X\' constants, W_bar = min(G_inf, 1/2)/2, p = 1e-6 (delta pi neglected here)')
for A in [0.05, 0.1, 0.2]:
    for th in [1/16, 1/4, 1.0]:
        w = min(Ginf(A, th), 0.5)/2; Gh, n = nstar(A, th, w); no, Ko = Kold(A, th, w, 1e-6)
        print(f'  A={A:.2f} th={th:.4f}: G_inf={Ginf(A, th):.3f} xi_X={np.sqrt((0.919 - (1 + th/2)*w)*w):.3f}  Lemma X: n={no}, K={Ko:.3g}   Lemma X-prime: n*={n}, K={Kslope(A, th, Gh, n, 1e-6):.1f}')

def propX(d1, A, th, p):
    # best certified lower bound on y = sqrt(p) d1 from Proposition X', using only (d1, A, th, p); None if hypotheses fail
    sp = np.sqrt(p)
    xmin = np.roots([0.5, p + eb, -(pl[1] - pl[0])]).real.max(); dbad = eb/2 + (pl[0] - pf.min())/xmin
    if d1 <= dbad or p > 0.25: return None
    s = np.arange(1, int(2*d1/bFb) + 3); dl = (1 - p)**(s - 1)*d1 - (s - 1)*bFb
    ok = (1 - p)*dl >= eb; S = int(np.argmin(ok)) if not ok.all() else len(s)
    A1 = A - DPI[S + 1]
    best = None
    for tau in np.linspace(0.02, 0.999, 500):
        Wb = tau*Ginf(A1, th); g0 = 0.919 - (1 + th/2)*Wb
        if g0 <= 0: break
        Gh, n = nstar(A1, th, Wb)
        if n is None: continue
        K = Kslope(A, th, Gh, n, p); Mbar = d1/g0 + 1
        slope = (1 - p)**Mbar*(d1 + (1 + A)*S/2)
        if slope >= K:
            rhs = Wb - 2*p*n/(1 - p)
            if rhs <= 0: continue
            y = (-sp + np.sqrt(p + 4*rhs/g0))*g0/2        # root of y^2/g0 + sqrt(p) y = rhs
            best = dict(tau=tau, n=n, K=K, slope=slope, y=y, S=S, dpiS=DPI[S + 1])
    return best

runs = []
for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
    d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap']); c = float(d['c'])
    if p > 1e-4: continue
    th = r/p; k = kap/np.sqrt(p); L, F, eL, eF = d['L'], d['F'], d['eL'], d['eF']; N = len(L) - 1
    pl_, pf_ = profits(1.21, 4.0, N); A = r*L[0] - pf_.min()
    ell = np.r_[0.0, L[1:] - L[:-1]]; dd = np.r_[0.0, F[:-1] - F[1:]]; W = p*np.cumsum(dd)
    capF = eF[1:] >= eb*(1 - 1e-9); MF = int(np.argmin(capF)) + 1
    runs.append(dict(c=c, th=th, k=k, p=p, A=A, d1=dd[1], y=np.sqrt(p)*dd[1], sl=np.sqrt(p)*ell[MF], G=W[-1], MF=MF))

print('\nB. Proposition X\' at the computed p, k = 0, c = 1 (hypotheses use only d1, A, theta, p)')
for o in runs:
    if o['c'] != 1 or o['k'] != 0: continue
    b = propX(o['d1'], o['A'], o['th'], o['p'])
    print(f"  th={o['th']:.4f} p={o['p']:.1e}: d1={o['d1']:.0f}, A={o['A']:.4f}; S={b['S']}, delta pi_(S+1)={b['dpiS']:.1e}; tau={b['tau']:.3f}, n*={b['n']}, "
          f"K={b['K']:.0f} <= slope bound {b['slope']:.0f}; certified sqrt(p) d1 >= {b['y']:.3f} (actual {o['y']:.3f})")

print('\nC. Run statistics per (c, theta, k = 0 or k > 0)')
keys = sorted(set((o['c'], o['th'], o['k'] > 0) for o in runs))
for c, th, kp in keys:
    g = [o for o in runs if o['c'] == c and o['th'] == th and (o['k'] > 0) == kp]
    rng = lambda kk: f"{min(o[kk] for o in g):.3f}..{max(o[kk] for o in g):.3f}"
    print(f"  c={c:g} th={th:.4f} {'k>0' if kp else 'k=0'} ({len(g)} runs, k up to {max(o['k'] for o in g):.1f}): A {rng('A')}; sqrt(p)*leader slope at follower exit {rng('sl')}; sqrt(p) d1 {rng('y')}")

print('\nD. Proposition Y on the runs, c = 1: A >= C#(G_lo) + th G_lo with G_lo from the run\'s own sqrt(p) d1')
for o in runs:
    if o['c'] != 1: continue
    sp = np.sqrt(o['p']); xi = o['y']; Glo = xi*xi/(2*(bFb + xi*sp)) - xi*sp
    Alo = (Glo*Glo/2 if Glo <= 2 else 2*Glo - 2) + o['th']*Glo
    print(f"  th={o['th']:.4f} k={o['k']:5.2f} p={o['p']:.1e}: y={xi:.3f}, G_lo={Glo:.4f} (G_inf={o['G']:.4f}), A >= {Alo:.4f} (actual {o['A']:.4f})")
