# Computer-assisted certificate for T3(b) on the truncated model (gaps 0..N), relative-value form.
# For an interval R=[r_lo,r_hi] of discount rates:
#  (1) parametric Krawczyk test: unique zero z(r) of Phi(.;r) in a box B for every r in R;
#  (2) slope test: (g(z(r'))-g(z(r)))/(r'-r) < 0 for all r != r' in R (strict decrease of growth).
import numpy as np, mpmath
from iv import IV, dn, up, u, TINY, midrad, matmul_abs_upper, matmul_float_iv, from_decimal, gamma
import t3core as T

# ---------------------------------------------------------------- rigorous constants
def profits_iv(lam_str, sig, N, prec=120):
    """Enclosures of pi_s (leader) and pi_{-s} (follower), s=0..N, for lam in the interval
    from_decimal(lam_str).  rho solves k(rho)=sig rho + rho^sig - q sig - q rho^(1-sig)=0, q=lam^-s,
    k strictly increasing in rho (unique root); verified by sign change with interval arithmetic."""
    iv = mpmath.iv; iv.prec = prec
    lamI = from_decimal(lam_str)
    lam_m = iv.mpf([float(lamI.lo), float(lamI.hi)])
    sig_m = iv.mpf(sig)
    plo = np.zeros(N+1); phi = np.zeros(N+1); flo = np.zeros(N+1); fhi = np.zeros(N+1)
    pl_f, pf_f = T.profits(float(lam_str), sig, N)
    def k(rho, q): return sig_m*rho + rho**sig - q*sig_m - q*rho**(1-sig)
    for s in range(N+1):
        if s == 0:
            rho = iv.mpf(1)
        else:
            q = lam_m**(-s)
            # float root (approx) -> bracket
            fq = float(lam_str)**(-s)
            from scipy.optimize import brentq
            g = lambda x: sig*x + x**sig - fq*sig - fq*x**(1-sig)
            r0 = brentq(g, 1e-100, 1.0, xtol=1e-300, rtol=1e-15)
            ok = False
            for rel in [1e-13, 1e-11, 1e-9, 1e-7]:
                a = iv.mpf(r0*(1-rel)); b = iv.mpf(r0*(1+rel))
                if k(a, q).b < 0 and k(b, q).a > 0:
                    ok = True; break
            assert ok, s
            rho = iv.mpf([a.a, b.b])
        piL = 1/(sig_m*rho**(sig-1) + 1)
        piF = rho**(sig-1)/(sig_m + rho**(sig-1))
        plo[s] = dn(float(piL.a)); phi[s] = up(float(piL.b))
        flo[s] = dn(float(piF.a)); fhi[s] = up(float(piF.b))
        if s == 0:  # exact 1/5
            pass
    return IV(plo, phi), IV(flo, fhi)

class Consts:
    def __init__(s, p_str, N, lam_str="1.21", sig=4.0, kap_str="0.01", c=1.0, eb=2.0):
        s.N = N; s.c = c; s.eb = eb
        if float(p_str) == 0.0:                           # p = 0 certificate: exact p = 0, q = 1
            s.p = IV(0.0, 0.0); s.q = IV(1.0, 1.0)
        else:
            s.p = from_decimal(p_str); s.q = 1 - s.p          # 1-p
        s.kap = from_decimal(kap_str)
        s.piL, s.piF = profits_iv(lam_str, sig, N)
        iv = mpmath.iv; iv.prec = 120
        lamI = from_decimal(lam_str)
        ll = iv.log(iv.mpf([float(lamI.lo), float(lamI.hi)]))
        s.lnlam = IV(dn(float(ll.a)), up(float(ll.b)))
        s.invc = IV(dn(1.0/c), up(1.0/c)) if c != 1.0 else IV(1.0, 1.0)
        s.inv2c = IV(dn(1.0/(2*c)), up(1.0/(2*c)))
        s.ceb = c*eb   # exact for c in {1,3}, eb=2
        s.half_ceb2 = IV(dn(c*eb*eb/2), up(c*eb*eb/2))
        s.Mf = T.Model(N=N, p=float(p_str), lam=float(lam_str), sig=sig, kap=float(kap_str), c=c, eb=eb)

# ---------------------------------------------------------------- monotone scalar maps on intervals
def _BR_pt(C, x, lower):
    y = x*(1.0/C.c) if C.c == 1.0 else (dn(x/C.c) if lower else up(x/C.c))
    return np.clip(y, 0.0, C.eb)
def BR(C, X): return IV(_BR_pt(C, X.lo, True), _BR_pt(C, X.hi, False))
def _Csh_pt(C, x):
    X = IV(x, x)
    quad = X*X*C.inv2c
    lin = X*C.eb - C.half_ceb2
    lo = np.where(x <= 0, 0.0, np.where(x >= C.ceb, lin.lo, quad.lo))
    hi = np.where(x <= 0, 0.0, np.where(x >= C.ceb, lin.hi, quad.hi))
    return IV(np.maximum(lo, 0.0), hi)
def Csh(C, X): return IV(_Csh_pt(C, X.lo).lo, _Csh_pt(C, X.hi).hi)
def dBR(C, X):
    """hull of difference quotients of BR over X (BR is piecewise linear with slopes 0, 1/c, 0)."""
    inside = (X.lo > 0) & (X.hi < C.ceb)
    outside = (X.hi < 0) | (X.lo > C.ceb)
    lo = np.where(inside, C.invc.lo, 0.0)
    hi = np.where(outside, 0.0, C.invc.hi)
    return IV(lo, hi)

# ---------------------------------------------------------------- pieces of z
def parts(C, Z):
    N = C.N
    zero = IV(np.zeros(1))
    a = Z[0]
    hL = IV(np.concatenate([[0.0], Z.lo[1:N+1]]), np.concatenate([[0.0], Z.hi[1:N+1]]))
    hF = IV(np.concatenate([[0.0], Z.lo[N+1:2*N+1]]), np.concatenate([[0.0], Z.hi[N+1:2*N+1]]))
    mu = Z[slice(2*N+1, 3*N+2)]
    return a, hL, hF, mu

def derived(C, Z):
    N = C.N; a, hL, hF, mu = parts(C, Z)
    yL = hL[slice(1, N+1)] - hL[slice(0, N)]                 # s=0..N-1
    G = C.q*hF[slice(0, N)] - hF[slice(1, N+1)]              # s=1..N  (index s-1)
    eta = BR(C, yL); bL = dBR(C, yL); cshd = eta            # Csh' = BR
    e = BR(C, G); bF = dBR(C, G)
    return a, hL, hF, mu, yL, G, eta, bL, e, bF

# ---------------------------------------------------------------- interval residual at a point
def Phi_iv(C, z, R):
    N = C.N; Z = IV(z, z)
    a, hL, hF, mu, yL, G, eta, bL, e, bF = derived(C, Z)
    out = []
    out.append(a - C.piL[0] - Csh(C, yL[0]) - eta[0]*hF[1])
    S = np.arange(1, N+1)
    eS = e  # index s-1
    cs = Csh(C, yL[slice(1, N)])               # s=1..N-1
    csN = IV(np.concatenate([cs.lo, [0.0]]), np.concatenate([cs.hi, [0.0]]))
    hLs = hL[S]; hLm = hL[S-1]
    lead = a + R*hLs - C.piL[S] - csN - (C.kap + C.q*eS)*(hLm - hLs) + C.p*eS*hLs
    out.append(lead)
    etaS = IV(np.concatenate([eta.lo[1:], [0.0]]), np.concatenate([eta.hi[1:], [0.0]]))  # eta_s s=1..N
    hFs = hF[S]; hFm = hF[S-1]
    hFp = IV(np.concatenate([hF.lo[2:], [0.0]]), np.concatenate([hF.hi[2:], [0.0]]))  # hF_{s+1}, dummy at N (eta_N=0)
    fol = a + R*hFs - C.piF[S] - etaS*(hFp - hFs) - C.kap*(hFm - hFs) - Csh(C, G)
    out.append(fol)
    # balance
    upr = IV(np.concatenate([[2*eta.lo[0]], eta.lo[1:]]), np.concatenate([[2*eta.hi[0]], eta.hi[1:]]))  # up_{s}, s=0..N-1
    outr = etaS + C.kap + eS
    dnr = C.kap + C.q*eS                               # dn_s, s=1..N
    mS = mu[S]; mm = mu[S-1]
    bal = mS*outr - mm*upr
    mp = IV(np.concatenate([mu.lo[2:], [0.0]]), np.concatenate([mu.hi[2:], [0.0]]))
    dnp = IV(np.concatenate([dnr.lo[1:], [0.0]]), np.concatenate([dnr.hi[1:], [0.0]]))
    bal = bal - mp*dnp
    out.append(bal)
    # normalisation: sum mu - 1 (rigorous sum bound)
    sm = np.sum(mu.lo); err = gamma(N+2)*np.sum(np.abs(mu.lo)) + TINY
    out.append(IV(dn(sm - 1 - err), up(sm - 1 + err)))
    from iv import concat
    return concat(out)

# ---------------------------------------------------------------- interval slope matrix over a box
def slope(C, Zlo, Zhi, R, want_g=True):
    N = C.N; n = 3*N+2; Z = IV(Zlo, Zhi)
    a, hL, hF, mu, yL, G, eta, bL, e, bF = derived(C, Z)
    rows = []; cols = []; vlo = []; vhi = []
    def add(r, c, v):
        r, c = np.broadcast_arrays(np.atleast_1d(r), np.atleast_1d(c)); r = r.copy(); c = c.copy()
        lo = np.broadcast_to(np.atleast_1d(v.lo), r.shape); hi = np.broadcast_to(np.atleast_1d(v.hi), r.shape)
        rows.append(r); cols.append(c); vlo.append(lo); vhi.append(hi)
    one = IV(1.0, 1.0)
    cL = lambda k: k; cF = lambda k: N+k; cM = lambda j: 2*N+1+j
    K = np.arange(1, N+1); Kn = np.arange(1, N); K2 = np.arange(2, N+1)
    def E(X, idx): return X[idx]
    # row 0
    add(0, 0, one); add(0, cL(1), -(eta[0] + hF[1]*bL[0])); add(0, cF(1), -eta[0])
    # leader rows k
    ek = e[K-1]; bFk = bF[K-1]
    Qk = hL[K] - C.q*hL[K-1]
    add(K, 0, IV(np.ones(N)))
    csd = IV(np.concatenate([eta.lo[1:], [0.0]]), np.concatenate([eta.hi[1:], [0.0]]))  # BR(yL_k), k=1..N (0 at N)
    add(K, cL(K), R + C.kap + ek + csd)
    add(Kn, cL(Kn+1), -eta[Kn])
    add(K2, cL(K2-1), -(C.kap + C.q*e[K2-1]))
    add(K2, cF(K2-1), C.q*Qk[K2-1]*bF[K2-1])
    add(K, cF(K), -(Qk*bFk))
    # follower rows N+k
    add(N+K, 0, IV(np.ones(N)))
    etak = csd
    BRG = e
    add(N+K, cF(K), R + etak + C.kap + BRG)
    add(N+Kn, cF(Kn+1), -eta[Kn])
    add(N+K2, cF(K2-1), -(C.kap + C.q*BRG[K2-1]))
    Ek = hF[Kn+1] - hF[Kn]
    add(N+Kn, cL(Kn+1), -(Ek*bL[Kn])); add(N+Kn, cL(Kn), Ek*bL[Kn])
    # balance rows 2N+j
    J = K; Jn = Kn
    add(2*N+J, cM(J), csd + C.kap + e[J-1])
    upr = IV(np.concatenate([[2*eta.lo[0]], eta.lo[1:]]), np.concatenate([[2*eta.hi[0]], eta.hi[1:]]))
    add(2*N+J, cM(J-1), -upr[J-1])
    add(2*N+Jn, cM(Jn+1), -(C.kap + C.q*e[Jn]))
    add(2*N+Jn, cL(Jn+1), mu[Jn]*bL[Jn]); add(2*N+Jn, cL(Jn), -(mu[Jn]*bL[Jn]))
    add(2*N+K2, cF(K2-1), mu[K2]*bF[K2-1]*C.q); add(2*N+J, cF(J), -(mu[J]*bF[J-1]))
    add(2*N+1, cL(1), -(mu[0]*bL[0]*2.0))
    add(2*N+K2, cL(K2), -(mu[K2-1]*bL[K2-1])); add(2*N+K2, cL(K2-1), mu[K2-1]*bL[K2-1])
    add(2*N+Jn, cF(Jn), -(mu[Jn+1]*C.q*C.q*bF[Jn])); add(2*N+Jn, cF(Jn+1), mu[Jn+1]*C.q*bF[Jn])
    add(np.full(N+1, 3*N+1), cM(np.arange(N+1)), IV(np.ones(N+1)))
    R_ = np.concatenate(rows); C_ = np.concatenate(cols); L_ = np.concatenate(vlo); H_ = np.concatenate(vhi)
    Slo = np.zeros((n, n)); Shi = np.zeros((n, n)); Ab = np.zeros((n, n)); Cn = np.zeros((n, n))
    np.add.at(Slo, (R_, C_), L_); np.add.at(Shi, (R_, C_), H_)
    np.add.at(Ab, (R_, C_), np.maximum(np.abs(L_), np.abs(H_))); np.add.at(Cn, (R_, C_), 1.0)
    err = up(2*u*np.maximum(Cn-1, 0)*Ab*1.01)
    S = IV(dn(Slo - err), up(Shi + err))
    # t = dPhi/dr = (0, hL, hF, 0)
    tl = np.zeros(n); th = np.zeros(n)
    tl[1:2*N+1] = Zlo[1:2*N+1]; th[1:2*N+1] = Zhi[1:2*N+1]
    out = dict(S=S, t=IV(tl, th))
    if want_g:
        w = C.q + C.p*IV(K.astype(float))
        gl = np.zeros(n); gh = np.zeros(n)
        cmu = C.lnlam*(C.kap + e*w)                    # coefficient of mu_s, s=1..N
        gl[cM(K)] = cmu.lo; gh[cM(K)] = cmu.hi
        cg = C.lnlam*mu[K]*w*bF                         # coefficient of G_s
        # hF_s: -cg_s ; hF_{s-1}: +(1-p) cg_s  (two contributions at hF_k for k<N)
        A1 = -cg; A2 = C.q*cg[K2-1]
        lo = A1.lo.copy(); hi = A1.hi.copy()
        lo[:-1] = dn(lo[:-1] + A2.lo); hi[:-1] = up(hi[:-1] + A2.hi)
        gl[cF(K)] = lo; gh[cF(K)] = hi
        out['sg'] = IV(gl, gh)
        # growth enclosure over the box
        terms = mu[K]*(C.kap + e*w)
        tot_lo = np.sum(terms.lo); tot_hi = np.sum(terms.hi); eb_ = gamma(N+1)*np.sum(terms.mag()) + TINY
        out['g'] = C.lnlam*IV(dn(tot_lo - eb_), up(tot_hi + eb_))
    return out

# ---------------------------------------------------------------- Krawczyk + slope test on one r-interval
def certify(C, z0, r_lo, r_hi, rho0=None, verbose=False, max_infl=6):
    Mf = C.Mf; N = C.N; n = 3*N+2
    R = IV(r_lo, r_hi)
    rm = 0.5*(r_lo + r_hi)
    z, nf = Mf.newton(z0.copy(), rm, maxit=100)
    if nf > 1e-10: return dict(ok=False, why=f"newton {nf:.1e}", z=z)
    J = Mf.jac(z, rm).toarray()
    Y = np.linalg.inv(J)
    tpt = np.zeros(n); tpt[1:2*N+1] = z[1:2*N+1]
    dz = -Y @ tpt
    if rho0 is None:
        rho = 1.5*np.abs(dz)*(r_hi - r_lo)/2 + 1e-9*np.abs(z) + 1e-13
    else:
        rho = rho0
    Fi = Phi_iv(C, z, R)
    fm, fr = midrad(Fi)
    Yfm, Yfr = matmul_float_iv(Y, fm, fr)
    base = up(np.abs(Yfm) + Yfr)                     # |Y Phi(z,R)| upper
    for it in range(max_infl):
        sl = slope(C, z - rho, z + rho, R, want_g=False)
        Sm, Sr = midrad(sl['S'])
        P = Y @ Sm
        D = np.eye(n) - P
        aY = np.abs(Y)
        Mx = up(np.abs(D)*(1+2*u)) + matmul_abs_upper(aY, np.abs(Sm))*(2*gamma(n+2)) + matmul_abs_upper(aY, Sr)
        Mx = up(Mx)
        beta = np.max(np.sum(Mx, axis=1))
        Krad = up(base + matmul_abs_upper(Mx, rho))
        if verbose: print(f"   infl {it}: beta={beta:.2e} max(Krad/rho)={np.max(Krad/rho):.3f}")
        if np.all(Krad < rho):
            break
        rho = np.maximum(rho, 1.3*Krad)
    else:
        return dict(ok=False, why=f"krawczyk beta={beta:.2e} ratio={np.max(Krad/rho):.2f}", z=z)
    # existence + uniqueness in z+-rho for all r in R; all zeros lie in z+-Krad
    rho2 = Krad
    sl = slope(C, z - rho2, z + rho2, R, want_g=True)
    Sm, Sr = midrad(sl['S'])
    D = np.eye(n) - Y @ Sm
    aY = np.abs(Y)
    M2 = up(up(np.abs(D)*(1+2*u)) + matmul_abs_upper(aY, np.abs(Sm))*(2*gamma(n+2)) + matmul_abs_upper(aY, Sr))
    beta2 = np.max(np.sum(M2, axis=1))
    if not beta2 < 1: return dict(ok=False, why=f"beta2 {beta2}", z=z)
    tm, tr = midrad(sl['t'])
    Ytm, Ytr = matmul_float_iv(Y, tm, tr)
    Yt_mag = up(np.abs(Ytm) + Ytr)
    W = up(np.max(Yt_mag)/(1 - beta2)*(1+4*u))
    eps = matmul_abs_upper(M2, np.full(n, W))
    for _ in range(3):   # refine: |w| <= |Yt| + eps
        eps = np.minimum(eps, matmul_abs_upper(M2, up(Yt_mag + eps)))
    # w = -S^{-1} t in  -Ytm +- (Ytr + eps)
    wm = -Ytm; wr = up(Ytr + eps)
    W_iv = IV(dn(wm - wr), up(wm + wr))
    prod = sl['sg']*W_iv
    dlo = np.sum(prod.lo); dhi = np.sum(prod.hi)
    errs = gamma(n+1)*np.sum(prod.mag()) + TINY
    slope_g = IV(dn(dlo - errs), up(dhi + errs))
    return dict(ok=bool(slope_g.hi < 0), why="slope" if slope_g.hi >= 0 else "", z=z, rho=rho, Krad=Krad,
                beta=beta, beta2=beta2, slope=(float(slope_g.lo), float(slope_g.hi)),
                g=(float(sl['g'].lo), float(sl['g'].hi)), dgdr_pt=float(T.grad_g(Mf, z) @ (-Y @ tpt)))
