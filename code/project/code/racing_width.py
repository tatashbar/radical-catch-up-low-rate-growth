# The tie gains force the racing region (Theorem T), and tighter enclosures of the limit constants.
#   Follower budget (follower at the cap at s, any leader effort):  d_{s+1} >= (1-p) d_s - beta_F,  beta_F = (C(eb) + r V0)/eb
#   Leader budget (follower at the cap at s, l_j >= 0 for j <= s):   l_{s+1} >= (1-p) l_s - beta_L, beta_L = (pi_inf - C(eb))^+/eb,
#                                                                     and l_{s+1} >= c eb once eb(1-p) l_s - pi_inf >= C(eb)
# Theorem T: from d_1 and x = l_1 alone, both firms are at the cap on 1..S_T.
# Part 1: the 40 stored runs with p <= 1e-4. Part 2 ('part2'): limit constants of Corollary C1 enclosed by adaptive interval arithmetic.
import sys, glob, numpy as np
from lf_solve import profits
from bounds_lib import BR
sys.path.insert(0, '../limit'); from limit import model
eb = 2.0; lnl = np.log(1.21)

def S_T(d1, x, p, c, bF, bL, LL, rho=None, smax=10**7):
    # largest S with: for all s <= S, (1-p) delta_s >= c eb and eb rho lam_s - LL >= c eb^2/2   (LL = pi_inf - r V0)
    rho = (1 - p) if rho is None else rho
    dl, lm = d1, x; S = 0
    for s in range(1, smax):
        if (1 - p)*dl < c*eb or eb*rho*lm - LL < c*eb*eb/2: return S
        S = s; dl = rho*dl - bF; lm = rho*lm - bL
    return S

def tridiag(diag, lo, up, rhs):
    # solve lo*x_{i-1} + diag*x_i + up*x_{i+1} = rhs_i, i = 0..n-1 with x_{-1} = x_n = 0 (Thomas)
    n = len(rhs); cp = np.zeros(n); dp = np.zeros(n)
    cp[0] = up[0]/diag[0]; dp[0] = rhs[0]/diag[0]
    for i in range(1, n):
        m = diag[i] - lo[i]*cp[i - 1]; cp[i] = up[i]/m if i < n - 1 else 0.0; dp[i] = (rhs[i] - lo[i]*dp[i - 1])/m
    x = np.zeros(n); x[-1] = dp[-1]
    for i in range(n - 2, -1, -1): x[i] = dp[i] - cp[i]*x[i + 1]
    return x

def barriers(r, p, kap, c, M, Dpi):
    # phi on 0..M with source Dpi_s (s = 1..M-1); h on 1..M with h_1 = 1, h_M = 0
    b = kap + (1 - p)*eb; a0 = r + kap + 2*eb; n = M - 1
    phi = np.zeros(len(Dpi))
    dg = np.full(n, a0); dg[-1] -= eb                       # reflecting right end: phi_M = phi_{M-1}, flat beyond M
    phi[1:M] = tridiag(dg, np.full(n, -b), np.full(n, -eb), Dpi[1:M]); phi[M:] = phi[M - 1]
    X1 = (phi[1] - c*eb/2)/(3 + (r + kap)/eb)
    # h: unknowns h_2..h_{M-1}; equation at s: a0 h_s - b h_{s-1} - eb h_{s+1} = 0, h_1 = 1 enters the first rhs
    h = np.zeros(M + 1); h[1] = 1.0
    if M > 2:
        n2 = M - 2; rhs = np.zeros(n2); rhs[0] = b*1.0
        h[2:M] = tridiag(np.full(n2, a0), np.full(n2, -b), np.full(n2, -eb), rhs)
    return phi, X1, h

cache = {}
def lim(th, k, c):
    key = (round(th, 8), round(k, 4), c)
    if key not in cache:
        R = model(th, k, c=c); cache[key] = dict(xs=R['xs'], g=R['g'], xx=R['xx'], f=R['f'])
    return cache[key]

if 'part2' not in sys.argv:
    print('Part 1: the 40 stored runs with p <= 1e-4 (largest p is 5e-5)')
    rows = []
    for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
        d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap']); c = float(d['c'])
        if p <= 0 or p > 1e-4: continue
        th = r/p; k = kap/np.sqrt(p); L, F, eL, eF = d['L'], d['F'], d['eL'], d['eF']; N = len(L) - 1; V0 = L[0]
        pl, pf = profits(1.21, 4.0, N); pinf = pl.max()
        ell = np.r_[0.0, L[1:] - L[:-1]]; dd = np.r_[0.0, F[:-1] - F[1:]]; x = ell[1]; d1 = dd[1]
        Ceb = c*eb*eb/2; pmin = pf.min(); rV = r*V0
        bF = (Ceb + rV - pmin)/eb; bFu = (Ceb + pinf)/eb; bL = max(pinf - rV - Ceb, 0.0)/eb; rho = 1 - p + kap/eb
        # Lemma TX: x >= c eb forces x = d1 + (rV0 - pi_0 + C(eb))/eb exactly; check it, and the threshold d_bad
        xmin_q = np.roots([1/(2*c), r + kap + eb, -(pl[1] - pl[0])]).real.max()
        dbad = c*eb/2 + c*(pl[0] - pmin)/xmin_q
        tx = x - (d1 + (rV - pl[0] + Ceb)/eb)
        lam1 = d1 + (rV - pl[0] + Ceb)/eb
        capF = eF[1:] >= eb*(1 - 1e-9); capL = eL[1:] >= eb*(1 - 1e-9)
        MF = int(np.argmin(capF)) + 1; ML = int(np.argmin(capL)) + 1; M = min(MF, ML)
        s = np.arange(1, MF)                      # follower at the cap on these gaps
        okl = np.all(ell[1:MF + 1] >= 0)
        sl = s[ell[s + 1] >= c*eb]
        resL = (ell[sl + 1] - (rho*ell[sl] - bL)).min()
        ST = S_T(d1, x, p, c, bF, bL, pinf - rV, rho); STu = S_T(d1, x, p, c, bFu, max(pinf - pmin - Ceb, 0)/eb, pinf - pmin, 1 - p)
        ST1 = S_T(d1, lam1, p, c, bF, bL, pinf - rV, rho)       # from d1 alone (Lemma TX)
        resF = (dd[s + 1] - (rho*dd[s] - bF)).min()
        Dpi = pl - pf; bx = (pinf - pl[0] + Ceb)/eb
        phi, X1, h = barriers(r, p, kap, c, M, Dpi); X1p = (phi[1] - max(bx, c*eb))/2
        gain = []
        for frac in (0.2, 0.5, 1.0):
            Mb = max(3, int(frac/np.sqrt(p))); phb, _, _ = barriers(r, p, kap, c, Mb, Dpi); Xb = (phb[1] - max(bx, c*eb))/2
            gain.append(S_T(Xb, Xb + (rV - pl[0] + Ceb)/eb, p, c, bF, bL, pinf - rV, rho)/Mb)
        rows.append(dict(tx=tx, X1=X1, X1p=X1p, gain=max(gain),  dbad=dbad, ST1=ST1, d1=d1, c=c, th=th, k=k, p=p, MF=MF, ML=ML, lag=ML - MF, resF=resF, resL=resL, okl=okl, ST=ST, STu=STu,
                         Mz=M*np.sqrt(p), STz=ST*np.sqrt(p), STuz=STu*np.sqrt(p), xs=lim(th, k, c)['xs'],
                         xz=x*np.sqrt(p), d1z=d1*np.sqrt(p), bF=bF, bFu=bFu, rV0=r*V0))
        o = rows[-1]
        print(f"  c={c:g} th={th:.4f} k={k:6.2f} p={p:.1e}: follower off at {MF}, leader off at {ML} (lag {o['lag']}); "
              f"min budget residual F {resF:+.3g}, L {resL:+.3g}, l>=0 on cap: {okl}; x sqrt p={o['xz']:.3f} d1 sqrt p={o['d1z']:.3f} "
              f"rV0={o['rV0']:.3f} beta_F={bF:.3f} (uniform {bFu:.3f}); x - (d1 + (rV0-pi0+C)/eb) = {tx:.2e}, d1/d_bad = {d1/dbad:.1f}; S_T sqrt p={o['STz']:.3f} (from d1 alone {ST1*np.sqrt(p):.3f}; crude uniform {o['STuz']:.3f}) vs M sqrt p={o['Mz']:.3f}, x*={o['xs']:.3f}; Theorem C: X1/d1={X1/d1:.3f}, X1'/d1={X1p/d1:.3f}; loop gain S(X1'(M))/M at M sqrt p = 0.2, 0.5, 1: {', '.join(f'{g:.3f}' for g in gain)}",
              flush=True)
    a = lambda kk: np.array([o[kk] for o in rows])
    print(f"  summary: leader lag {a('lag').min()}..{a('lag').max()} gaps; min follower budget residual {a('resF').min():.3g}; "
          f"min leader budget residual {a('resL').min():.3g}; l >= 0 on the follower's cap region on all runs: {all(a('okl'))}")
    print(f"  S_T/M: {np.min(a('ST')/np.minimum(a('MF'), a('ML'))):.3f} .. {np.max(a('ST')/np.minimum(a('MF'), a('ML'))):.3f}; "
          f"uniform beta_F: {np.min(a('STu')/np.minimum(a('MF'), a('ML'))):.3f} .. {np.max(a('STu')/np.minimum(a('MF'), a('ML'))):.3f}")
    print(f"  Theorem C(2'): X1'/d1 {np.min(a('X1p')/a('d1')):.3f}..{np.max(a('X1p')/a('d1')):.3f} (old X1/d1 {np.min(a('X1')/a('d1')):.3f}..{np.max(a('X1')/a('d1')):.3f}); largest loop gain {a('gain').max():.3f}")
    print(f"  Lemma TX identity error max {np.abs(a('tx')).max():.2e}; d1/d_bad min {np.min(a('d1')/a('dbad')):.1f}; from d1 alone S/M: {np.min(a('ST1')/np.minimum(a('MF'), a('ML'))):.3f} .. {np.max(a('ST1')/np.minimum(a('MF'), a('ML'))):.3f}")
    print(f"  x sqrt p: {a('xz').min():.3f}..{a('xz').max():.3f}; d1 sqrt p: {a('d1z').min():.3f}..{a('d1z').max():.3f}; rV0: {a('rV0').min():.3f}..{a('rV0').max():.3f}")
else:
    from mpmath import iv
    iv.dps = 20
    pl, pf = profits(1.21, 4.0, 400); c = 1.0; dpi = pf - pf[400]
    Dinf = iv.mpf(np.floor((pl[400] - pf[400])*1e6)/1e6)
    one = iv.mpf(1)
    def em1(t):                        # 1 - e^{-t} for t >= 0, as an interval, without cancellation in the width
        return one - iv.exp(-t)
    def consts(th, k, m):
        a = th + eb; sq = iv.sqrt(k*k + 4*eb*a); lp = (k + sq)/(2*eb); lmn = (sq - k)/(2*eb)   # lmn = |lambda_-| > 0
        dl = sq/eb                                                                            # lambda_+ - lambda_- = sq/eb
        q = iv.exp(-dl*m)
        dPhi0 = (Dinf/a)*lp*lmn*(one - q)/(lp + lmn*q)                                         # reflecting problem, Phi'(0)
        xi1 = dPhi0/2                                                                          # Theorem C(2'): d_1 >= (phi_1 - O(1))/2
        # int_0^m H, H(z) = e^{lambda_- z}(1 - e^{-dl(m - z)})/(1 - e^{-dl m}); integral = [ (1-e^{-lmn m})/lmn - (e^{-lmn m} - e^{-dl m})/lp ] / (1 - q)
        e1 = iv.exp(-lmn*m)
        IH = ((one - e1)/lmn - e1*(one - iv.exp(-(dl - lmn)*m))/lp)/(one - q)
        return xi1, xi1*IH
    def enclose(t0, t1, k0, k1, m, tol=0.04, depth=0):
        xi1, G = consts(iv.mpf([t0, t1]), iv.mpf([k0, k1]), iv.mpf(m))
        wide = (float(G.b) - float(G.a)) > tol*abs(float(G.mid)) or (float(xi1.b) - float(xi1.a)) > tol*abs(float(xi1.mid))
        if wide and depth < 30:
            if (np.log(t1/t0) if t0 > 0 else 1) >= (k1 - k0)/(1 + k1):    # compare log-width in theta with k-width on the scale 1 + k
                tm = np.sqrt(t0*t1); A = enclose(t0, tm, k0, k1, m, tol, depth + 1); B = enclose(tm, t1, k0, k1, m, tol, depth + 1)
            else:
                km = 0.5*(k0 + k1); A = enclose(t0, t1, k0, km, m, tol, depth + 1); B = enclose(t0, t1, km, k1, m, tol, depth + 1)
            return min(A[0], B[0]), min(A[1], B[1])
        return float(xi1.a), float(G.a)
    def pointwise(t0, t1, kb, m, n=25):
        best = (np.inf, np.inf)
        for t in np.geomspace(t0, t1, n):
            for k in (np.linspace(0, kb, n) if kb > 0 else [0.0]):
                xi1, G = consts(iv.mpf(t), iv.mpf(k), iv.mpf(m)); best = (min(best[0], float(xi1.mid)), min(best[1], float(G.mid)))
        return best
    eps = 0.1
    def box(args):
        m, th_lo, Th, kb = args
        xi1, GC = enclose(th_lo, Th, 0.0, float(kb), m)
        pw = pointwise(th_lo, Th, kb, m)
        ths = np.geomspace(th_lo, Th, 5); ks = np.linspace(0, kb, 3) if kb > 0 else [0.0]
        gmin = min(lim(float(t), float(k), c)['g'] for t in ths for k in ks)
        s1 = int(np.argmax(dpi[1:] <= eps*th_lo*GC)) + 1
        e = float(BR((1 - eps)*GC, c)); fl = lnl*2*eb*e/(2*eb + e)
        return (f"  m={m:.2f} theta in [{th_lo:.4f},{Th:.2f}], k <= {kb}: xi1 >= {xi1:.4f} (pointwise min {pw[0]:.4f})  "
                f"G_C >= {GC:.4f} (pointwise min {pw[1]:.4f})  s1={s1}  floor={fl:.5f}  min g_lim={gmin:.4f}  ratio={fl/gmin:.3f}")
    print("Part 2: limit (p -> 0) constants of Corollary C1 with Theorem C(2') (xi1 = Phi'(0)/2), enclosed on boxes by adaptive interval arithmetic "
          "(each leaf at most 4% relative width, depth up to 30), c = 1; floor of Corollary C2 at eps = 0.1. These are limits, not bounds at a computed p.", flush=True)
    from multiprocessing import Pool
    jobs = [(m, a, b, kb) for m in (0.5,) for a, b in [(1/4, 1), (1/16, 1), (1/16, 1/4), (1/64, 1/4), (1/256, 1/16)] for kb in (0, 2, 5)]  # m = 0.25 not used
    with Pool(4) as P:
        for line in P.imap(box, jobs): print(line, flush=True)
