# Polynomial barrier, exit quantities of Lemma X, and Corollary T2 (small-p threshold).
# Part 1 (default): on the 40 stored runs
#   (a) Theorem P: the explicit polynomial barrier P_M <= phi^M_1 <= D_1, and its limit against the exact Phi'_m(0);
#   (b) the exit quantities of Lemma X: A = r V0 - pi_{-inf}, W at the follower's exit, G_inf(A), the collapse constants.
# Part 2 ('part2'): Corollary T2 on the box k = 0, theta in [1/16, 1], c = 1: explicit finite-p floor under D1(xi), and p0.
import sys, glob, numpy as np
from lf_solve import profits
from bounds_lib import BR
sys.path.insert(0, '../limit'); from limit import model
eb = 2.0; lnl = np.log(1.21)

def tridiag(diag, lo, up, rhs):
    n = len(diag); c = np.zeros(n); d = np.zeros(n); c[0] = up[0]/diag[0]; d[0] = rhs[0]/diag[0]
    for i in range(1, n):
        m = diag[i] - lo[i]*c[i - 1]; c[i] = up[i]/m if i < n - 1 else 0.0; d[i] = (rhs[i] - lo[i]*d[i - 1])/m
    x = np.zeros(n); x[-1] = d[-1]
    for i in range(n - 2, -1, -1): x[i] = d[i] - c[i]*x[i + 1]
    return x

def phi1(r, p, kap, M, Dpi):
    b = kap + (1 - p)*eb; a0 = r + kap + 2*eb; n = M - 1
    dg = np.full(n, a0); dg[-1] -= eb
    return tridiag(dg, np.full(n, -b), np.full(n, -eb), Dpi[1:M])[0]

def P_barrier(r, p, kap, M, Dpi, s0):
    # Theorem P: psi_s = beta s(2M-1-s) - q_s, q_s = Q s(2 s0 - s)/2 (s <= s0), flat beyond; P_M = psi_1
    if not (1 <= s0 < M) or p*(s0 + 0.5) >= 1: return -np.inf
    D = Dpi[s0]; beta = D/(2*eb + 2*kap*M + (r + p*eb)*M*M); Q = D/(eb*(1 - p*(s0 + 0.5)))
    return 2*beta*(M - 1) - Q*(s0 - 0.5)

def Ginf(A, th):   # root of C#(G) + th G = A, c = 1, eb = 2 (G <= 2 when A <= 2 + 2 th)
    return np.sqrt(th*th + 2*A) - th

def collapse(A1, th, Wb, p, c=1.0):
    # Lemma X constants: G_hat, gamma, n, and the leader slope K needed to keep the leader at the cap for n gaps
    Cb = c*eb*eb/2; Dinf = 1.0
    if A1 - th*Wb <= 0: return None
    Gh = np.sqrt(2*(A1 - th*Wb))
    gam = min(Gh - Wb, 1 + A1/2 - (2 + th)*Wb/2)
    if gam <= 0: return None
    n = int(np.ceil((2 - Gh)/gam)) + 1
    K = (Cb + Dinf)/(Gh*(1 - p))*(eb/(Gh*(1 - p)))**(n - 1)
    return Gh, gam, n, K

if 'part2' not in sys.argv:
    print('Part 1: the 40 stored runs with p <= 1e-4')
    rows = []
    for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
        d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap']); c = float(d['c'])
        if p <= 0 or p > 1e-4: continue
        th = r/p; k = kap/np.sqrt(p); L, F, eL, eF = d['L'], d['F'], d['eL'], d['eF']; N = len(L) - 1; V0 = L[0]
        pl, pf = profits(1.21, 4.0, N); Dpi = pl - pf; pmin = pf.min(); A = r*V0 - pmin
        ell = np.r_[0.0, L[1:] - L[:-1]]; dd = np.r_[0.0, F[:-1] - F[1:]]; x = ell[1]; d1 = dd[1]
        capF = eF[1:] >= eb*(1 - 1e-9); capL = eL[1:] >= eb*(1 - 1e-9)
        MF = int(np.argmin(capF)) + 1; ML = int(np.argmin(capL)) + 1; M = min(MF, ML)
        ph = phi1(r, p, kap, M, Dpi)
        best = max((P_barrier(r, p, kap, M, Dpi, s0), s0) for s0 in range(1, min(M - 1, 60)))
        W = p*np.cumsum(dd); G = (1 - p)*dd + W      # W_s = p w_s, G_s
        Gi = Ginf(A, th) if c == 1 else np.nan
        # exact follower identity at the cap: d_{s+1} = G_s + (dpi_s - C - A + th W_s)/eb  (k = 0 only)
        rows.append(dict(c=c, th=th, k=k, p=p, M=M, MF=MF, PM=best[0], s0=best[1], ph=ph, D1=x + d1, A=A, WM=W[MF], Gi=Gi,
                         WinfG=W[-1], Ginf_run=G[-1], lM=ell[MF]))
        o = rows[-1]
        print(f"  c={c:g} th={th:.4f} k={k:6.2f} p={p:.1e}: M={M}; Theorem P: P_M={o['PM']:.2f} (s0={o['s0']}) <= phi_1={ph:.2f} <= D_1={x + d1:.2f}; "
              f"P_M/phi_1={o['PM']/ph:.3f}; A={A:.4f}; W at follower exit={o['WM']:.4f}, G_inf(A)={Gi:.4f}, W_end={W[-1]:.4f}; leader slope at exit={ell[MF]:.1f}", flush=True)
    a = lambda kk: np.array([o[kk] for o in rows])
    ok = np.all(a('PM') <= a('ph') + 1e-9) and np.all(a('ph') <= a('D1') + 1e-9)
    print(f"  summary: P_M <= phi_1 <= D_1 on all runs: {ok}; P_M/phi_1 {np.min(a('PM')/a('ph')):.3f}..{np.max(a('PM')/a('ph')):.3f}; "
          f"P_M/D_1 {np.min(a('PM')/a('D1')):.3f}..{np.max(a('PM')/a('D1')):.3f}")
    c1 = a('c') == 1
    print(f"  c = 1 runs: A {a('A')[c1].min():.4f}..{a('A')[c1].max():.4f}; W_exit/G_inf(A) {np.min(a('WM')[c1]/a('Gi')[c1]):.3f}..{np.max(a('WM')[c1]/a('Gi')[c1]):.3f}; "
          f"W_end/G_inf(A) {np.min(a('WinfG')[c1]/a('Gi')[c1]):.3f}..{np.max(a('WinfG')[c1]/a('Gi')[c1]):.3f}")
    print('  Limit of Theorem P against the exact reflecting barrier (k = 0): xi_P(m) = Dinf m/(eb + k m + (th + eb) m^2/2) vs Phi_m\'(0)')
    for th in [1/16, 1/4, 1.0]:
        for k in [0.0, 2.0]:
            for m in [0.25, 0.5, 1.0]:
                a_ = th + eb; sq = np.sqrt(k*k + 4*eb*a_); lp = (k + sq)/(2*eb); lmn = (sq - k)/(2*eb); q = np.exp(-sq/eb*m)
                ex = (1/a_)*lp*lmn*(1 - q)/(lp + lmn*q); xp = m/(eb + k*m + a_*m*m/2)
                print(f"    th={th:.4f} k={k:.0f} m={m:.2f}: xi_P={xp:.4f}, Phi'(0)={ex:.4f}, ratio {xp/ex:.3f}")
    print('  Lemma X constants at sample (A, theta), W_bar = G_inf(A)/2, p = 1e-6:')
    for A1 in [0.05, 0.1, 0.2]:
        for th in [1/16, 1/4, 1.0]:
            Wb = Ginf(A1, th)/2; cl = collapse(A1, th, Wb, 1e-6)
            print(f"    A={A1:.2f} th={th:.4f}: G_inf={Ginf(A1, th):.3f}, G_hat={cl[0]:.3f}, gamma={cl[1]:.3f}, n={cl[2]}, K1={cl[3]:.3g}")
else:
    # Corollary T2 at k = 0, c = 1, eps = 0.1, theta in [1/16, 1].
    # Every condition is monotone in p, so the good set is an interval (0, p0] and p0 is found by bisection:
    #   d1 = xi/sqrt p decreases in p and d_bad increases in p (x_min decreases);
    #   S(p) (follower at the cap on [1, S] by Lemma BF alone) is nonincreasing in p;
    #   G_lo(p) = xi^2/(2(bF + xi sqrt p)) - xi sqrt p decreases in p, so s1(G_lo(p)) is nondecreasing in p.
    # theta enters only through s1 (worst at theta = 1/16) and x_min (worst at r = p, i.e. theta = 1).
    c = 1.0; Cb = c*eb*eb/2; Dinf = 1.0; eps = 0.1; thlo = 1/16
    pl, pf = profits(1.21, 4.0, 4000); dpi = pf - pf[-1]; pmin = pf.min()
    bFb = (Cb + Dinf)/eb
    def parts(xi, p):
        sp = np.sqrt(p); d1 = xi/sp
        xmin = np.roots([1/(2*c), p + eb, -(pl[1] - pl[0])]).real.max(); dbad = c*eb/2 + c*(pl[0] - pmin)/xmin
        s = np.arange(1, int(2*d1/bFb) + 3); dl = (1 - p)**(s - 1)*d1 - (s - 1)*bFb
        okc = (1 - p)*dl >= c*eb; S = int(np.argmin(okc)) if not okc.all() else len(s)
        Glo = xi*xi/(2*(bFb + xi*sp)) - xi*sp
        GT = p*np.sum(np.maximum(dl, 0))
        s1 = int(np.argmax(dpi[1:] <= eps*thlo*Glo)) + 1 if Glo > 0 else 10**9
        return dict(d1=d1, dbad=dbad, S=S, Ssp=S*sp, Glo=Glo, GT=GT, s1=s1, ok=(d1 > dbad and s1 <= S and Glo > 0))
    def floor_of(G):
        e = float(BR((1 - eps)*G, c)); return lnl*2*eb*e/(2*eb + e)
    gl = min(model(t, 0.0, c=c)['g'] for t in np.geomspace(1/16, 1, 5))
    print(f'Part 2: Corollary T2, k = 0, c = 1, theta in [1/16, 1], eps = 0.1; smallest limit growth rate on a 5-point theta grid g_lim = {gl:.4f}')
    for xi in [0.2, 0.3, 0.5, 0.7, 0.85]:
        lo, hi = 1e-14, 0.25
        assert parts(xi, lo)['ok']
        if parts(xi, hi)['ok']: p0 = hi
        else:
            for _ in range(200):
                mid = np.sqrt(lo*hi)
                if parts(xi, mid)['ok']: lo = mid
                else: hi = mid
            p0 = lo
        a = parts(xi, p0); b = parts(xi, 1e-14)
        print(f"  xi={xi}: p0={p0:.3e}; at p0: d1={a['d1']:.1f} (d_bad={a['dbad']:.2f}), S={a['S']}, s1={a['s1']}, G_lo={a['Glo']:.4f}, "
              f"uniform floor for p <= p0: {floor_of(a['Glo']):.5f} ({floor_of(a['Glo'])/gl:.3f} of g_lim); "
              f"limit p -> 0: G_lo={b['Glo']:.4f} (= xi^2/(2 bF) = {xi*xi/(2*bFb):.4f}), floor {floor_of(b['Glo']):.5f} ({floor_of(b['Glo'])/gl:.3f} of g_lim)")
        for p in [1e-8, 1e-6, 1e-5, 1e-4]:
            q = parts(xi, p)
            print(f"     p={p:.0e}: " + (f"S sqrt p={q['Ssp']:.3f}, s1={q['s1']}, G_lo={q['Glo']:.4f} (p sum of delta+ = {q['GT']:.4f}), floor={floor_of(q['Glo']):.5f}" if q['ok'] else
                                     f"conditions fail (d1={q['d1']:.1f} vs d_bad={q['dbad']:.2f}; s1={q['s1']} vs S={q['S']})"))
