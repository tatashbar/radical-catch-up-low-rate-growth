# Certificate with first-order affine forms in Delta = r - rm (keeps the correlation of the branch along r).
# For R=[r_lo,r_hi] (rm, h with R inside rm+[-h,h]), predictor c(r)=zt+Delta*zd, box c(r)+[-rho,rho]:
#   (K) |Y Phi(c(r),r)| + |I - Y S| rho < rho for all r in R  ==> unique zero z(r) in c(r)+[-rho,rho]
#       (Krawczyk with slope matrices; S ranges over slopes between points of the cross-section at r).
#   (D) for every r in R and every generalised Jacobian J at z(r): grad g . (-J^{-1} t) < 0,  t = dPhi/dr.
#       Since r -> z(r) is Lipschitz and g o z is Lipschitz, (D) gives g strictly decreasing on R.
import numpy as np
from iv import IV, dn, up, u, TINY, gamma, matmul_abs_upper
from af2 import AF, AFctx, af_concat, af_where
import cert as CE, t3core as T

def _forced(ctx, Y, mode, lin, cap, zer):
    if mode is None: return lin, cap, zer
    mode = np.asarray(mode)
    f = mode > 0
    return (np.where(f, mode == 1, lin), np.where(f, mode == 2, cap), np.where(f, mode == 3, zer))
def BR_af(C, Y, mode=None):
    X = Y.hull(); ctx = Y.ctx
    lin = (X.lo > 0) & (X.hi < C.ceb); cap = X.lo >= C.ceb; zer = X.hi <= 0
    lin, cap, zer = _forced(ctx, Y, mode, lin, cap, zer)
    fb = AF.const(ctx, CE.BR(C, X))
    out = af_where(lin, Y*C.invc if C.c != 1.0 else Y, fb)
    out = af_where(cap, AF.const(ctx, IV(np.full(X.lo.shape, C.eb))), out)
    out = af_where(zer, AF.const(ctx, IV(np.zeros(X.lo.shape))), out)
    return out
def Csh_af(C, Y, mode=None):
    X = Y.hull(); ctx = Y.ctx
    lin = (X.lo > 0) & (X.hi < C.ceb); cap = X.lo >= C.ceb; zer = X.hi <= 0
    lin, cap, zer = _forced(ctx, Y, mode, lin, cap, zer)
    fb = AF.const(ctx, CE.Csh(C, X))
    out = af_where(lin, Y*Y*C.inv2c, fb)
    out = af_where(cap, Y*C.eb - C.half_ceb2, out)
    out = af_where(zer, AF.const(ctx, IV(np.zeros(X.lo.shape))), out)
    return out
def dBR_af(C, Y, mode=None):
    d = CE.dBR(C, Y.hull())
    if mode is not None:
        mode = np.asarray(mode)
        lo = np.where(mode == 1, C.invc.lo, np.where(mode >= 2, 0.0, d.lo))
        hi = np.where(mode == 1, C.invc.hi, np.where(mode >= 2, 0.0, d.hi))
        d = IV(lo, hi)
    return AF.const(Y.ctx, d)

def zero_af(ctx, k=1): return AF(ctx, np.zeros(k))

def af_sum(X):
    ctx = X.ctx; n = X.c0.size; g = gamma(n+2)
    t0 = np.sum(X.c0); t1 = np.sum(X.c1); t2 = np.sum(X.c2)
    err = up(g*(np.sum(np.abs(X.c0)) + ctx.h*np.sum(np.abs(X.c1)) + ctx.h2*np.sum(np.abs(X.c2)) + np.sum(X.E.mag()))) + TINY
    El = np.sum(X.E.lo); Eh = np.sum(X.E.hi)
    return AF(ctx, np.array([t0]), np.array([t1]), np.array([t2]), IV(np.array([dn(El - err)]), np.array([up(Eh + err)])))

def derived_af(C, Z, pure=None):
    N = C.N; ctx = Z.ctx
    a = Z[slice(0, 1)]
    hL = af_concat([zero_af(ctx), Z[slice(1, N+1)]]); hF = af_concat([zero_af(ctx), Z[slice(N+1, 2*N+1)]])
    mu = Z[slice(2*N+1, 3*N+2)]
    yL = hL[slice(1, N+1)] - hL[slice(0, N)]                 # s=0..N-1
    G = hF[slice(0, N)]*C.q - hF[slice(1, N+1)]              # s=1..N (index s-1)
    mL = C.Mf.modeL[0:N]; mF = C.Mf.modeF[1:N+1]
    eta = BR_af(C, yL, mL); bL = dBR_af(C, yL, mL)
    e = BR_af(C, G, mF); bF = dBR_af(C, G, mF)
    if pure is not None:
        oL, oF = pure
        mL = ~np.isnan(oL); mF = ~np.isnan(oF)
        if mL.any(): bL = af_where(mL, AF.const(ctx, IV(np.nan_to_num(oL))), bL)
        if mF.any(): bF = af_where(mF, AF.const(ctx, IV(np.nan_to_num(oF))), bF)
    return a, hL, hF, mu, yL, G, eta, bL, e, bF

def ext0(A):  # append a zero component
    return af_concat([A, zero_af(A.ctx)])

def Phi_af(C, Z, R):
    N = C.N; ctx = Z.ctx
    a, hL, hF, mu, yL, G, eta, bL, e, bF = derived_af(C, Z)
    S = np.arange(1, N+1)
    A = a[np.zeros(N, int)]
    piL = AF.const(ctx, C.piL); piF = AF.const(ctx, C.piF)
    row0 = a - piL[slice(0, 1)] - Csh_af(C, yL[slice(0, 1)], C.Mf.modeL[0:1]) - eta[slice(0, 1)]*hF[slice(1, 2)]
    csN = ext0(Csh_af(C, yL[slice(1, N)], C.Mf.modeL[1:N]))
    hLs = hL[S]; hLm = hL[S-1]
    lead = A + R*hLs - piL[S] - csN - (e*C.q + C.kap)*(hLm - hLs) + e*C.p*hLs
    etaS = ext0(eta[slice(1, N)])
    hFs = hF[S]; hFm = hF[S-1]; hFp = ext0(hF[slice(2, N+1)])
    fol = A + R*hFs - piF[S] - etaS*(hFp - hFs) - (hFm - hFs)*C.kap - Csh_af(C, G, C.Mf.modeF[1:N+1])
    upr = af_concat([eta[slice(0, 1)]*2.0, eta[slice(1, N)]])        # up_{s}, s=0..N-1
    outr = etaS + C.kap + e
    dnr = e*C.q + C.kap
    bal = mu[S]*outr - mu[S-1]*upr - ext0(mu[slice(2, N+1)])*ext0(dnr[slice(1, N)])
    # normalisation
    nrm = af_sum(mu) - 1.0
    return af_concat([row0, lead, fol, bal, nrm])

def straddlers(C, Z):
    """components whose hull straddles the cap kink c*eb (natural mode only)."""
    N = C.N
    a, hL, hF, mu, yL, G, eta, bL, e, bF = derived_af(C, Z)
    XL = yL.hull(); XF = G.hull()
    sL = np.nonzero((XL.lo < C.ceb) & (XL.hi > C.ceb) & (C.Mf.modeL[0:N] == 0))[0]
    sF = np.nonzero((XF.lo < C.ceb) & (XF.hi > C.ceb) & (C.Mf.modeF[1:N+1] == 0))[0]
    return sL, sF

def slope_af(C, Z, R, want_g=True, pure=None):
    N = C.N; n = 3*N+2; ctx = Z.ctx
    a, hL, hF, mu, yL, G, eta, bL, e, bF = derived_af(C, Z, pure)
    rows, cols, ents = [], [], []
    def add(r, c, v):
        r, c = np.broadcast_arrays(np.atleast_1d(r), np.atleast_1d(c))
        k = r.size
        v0 = np.broadcast_to(np.atleast_1d(v.c0), (k,)); v1 = np.broadcast_to(np.atleast_1d(v.c1), (k,)); v2 = np.broadcast_to(np.atleast_1d(v.c2), (k,))
        vl = np.broadcast_to(np.atleast_1d(v.E.lo), (k,)); vh = np.broadcast_to(np.atleast_1d(v.E.hi), (k,))
        rows.append(r.copy()); cols.append(c.copy()); ents.append((v0, v1, vl, vh, v2))
    one = AF(ctx, np.ones(1))
    cL = lambda k: k; cF = lambda k: N+k; cM = lambda j: 2*N+1+j
    K = np.arange(1, N+1); Kn = np.arange(1, N); K2 = np.arange(2, N+1)
    add(0, 0, one); add(0, cL(1), -(eta[slice(0, 1)] + hF[slice(1, 2)]*bL[slice(0, 1)])); add(0, cF(1), -eta[slice(0, 1)])
    ek = e; bFk = bF
    Qk = hL[K] - hL[K-1]*C.q
    csd = ext0(eta[slice(1, N)])          # BR(yL_k), k=1..N
    add(K, 0, AF(ctx, np.ones(N)))
    add(K, cL(K), R + ek + csd + C.kap)
    add(Kn, cL(Kn+1), -eta[Kn])
    add(K2, cL(K2-1), -(e[K2-1]*C.q + C.kap))
    add(K2, cF(K2-1), Qk[K2-1]*bF[K2-1]*C.q)
    add(K, cF(K), -(Qk*bFk))
    add(N+K, 0, AF(ctx, np.ones(N)))
    add(N+K, cF(K), R + csd + e + C.kap)
    add(N+Kn, cF(Kn+1), -eta[Kn])
    add(N+K2, cF(K2-1), -(e[K2-1]*C.q + C.kap))
    Ek = hF[Kn+1] - hF[Kn]
    add(N+Kn, cL(Kn+1), -(Ek*bL[Kn])); add(N+Kn, cL(Kn), Ek*bL[Kn])
    J = K; Jn = Kn
    add(2*N+J, cM(J), csd + e + C.kap)
    upr = af_concat([eta[slice(0, 1)]*2.0, eta[slice(1, N)]])
    add(2*N+J, cM(J-1), -upr[J-1])
    add(2*N+Jn, cM(Jn+1), -(e[Jn]*C.q + C.kap))
    add(2*N+Jn, cL(Jn+1), mu[Jn]*bL[Jn]); add(2*N+Jn, cL(Jn), -(mu[Jn]*bL[Jn]))
    add(2*N+K2, cF(K2-1), mu[K2]*bF[K2-1]*C.q); add(2*N+J, cF(J), -(mu[J]*bF[J-1]))
    add(2*N+1, cL(1), -(mu[slice(0, 1)]*bL[slice(0, 1)]*2.0))
    add(2*N+K2, cL(K2), -(mu[K2-1]*bL[K2-1])); add(2*N+K2, cL(K2-1), mu[K2-1]*bL[K2-1])
    add(2*N+Jn, cF(Jn), -(mu[Jn+1]*bF[Jn]*C.q*C.q)); add(2*N+Jn, cF(Jn+1), mu[Jn+1]*bF[Jn]*C.q)
    add(np.full(N+1, 3*N+1), cM(np.arange(N+1)), AF(ctx, np.ones(N+1)))
    R_ = np.concatenate(rows); C_ = np.concatenate(cols)
    V0 = np.concatenate([x[0] for x in ents]); V1 = np.concatenate([x[1] for x in ents])
    VL = np.concatenate([x[2] for x in ents]); VH = np.concatenate([x[3] for x in ents])
    V2 = np.concatenate([x[4] for x in ents])
    S0 = np.zeros((n, n)); S1 = np.zeros((n, n)); S2 = np.zeros((n, n)); EL = np.zeros((n, n)); EH = np.zeros((n, n)); A2 = np.zeros((n, n))
    A0 = np.zeros((n, n)); A1 = np.zeros((n, n)); AE = np.zeros((n, n)); Cn = np.zeros((n, n))
    for M_, V in ((S0, V0), (S1, V1), (S2, V2), (EL, VL), (EH, VH)): np.add.at(M_, (R_, C_), V)
    np.add.at(A2, (R_, C_), np.abs(V2))
    np.add.at(A0, (R_, C_), np.abs(V0)); np.add.at(A1, (R_, C_), np.abs(V1))
    np.add.at(AE, (R_, C_), np.maximum(np.abs(VL), np.abs(VH))); np.add.at(Cn, (R_, C_), 1.0)
    k = np.maximum(Cn - 1, 0)*2.1*u
    err = up(k*(A0 + ctx.h*A1 + ctx.h2*A2 + AE)) + TINY*(Cn > 0)
    nz = Cn > 0
    ES = IV(np.where(nz, dn(EL - err), 0.0), np.where(nz, up(EH + err), 0.0))
    tZ = af_concat([zero_af(ctx), Z[slice(1, 2*N+1)], zero_af(ctx, N+1)])
    out = dict(S0=S0, S1=S1, S2=S2, ES=ES, t=tZ)
    if want_g:
        w = AF.const(ctx, C.q + C.p*IV(K.astype(float)))
        lnl = AF.const(ctx, C.lnlam)
        cmu = (e*w + C.kap)*lnl
        cg = mu[K]*w*bF*lnl
        A1_ = -cg; A2_ = cg[K2-1]*C.q
        hFcoef = A1_ + ext0(A2_)
        sg = af_concat([AF(ctx, np.zeros(N+1)), hFcoef, AF(ctx, np.zeros(1)), cmu])   # order: a,hL(N),hF(N),mu0,mu1..N
        # careful ordering: indices 0..N are a,hL ; N+1..2N hF ; 2N+1 mu0 ; 2N+2.. mu_1..N
        out['sg'] = sg
        terms = mu[K]*(e*w + C.kap)
        out['g_hull'] = (terms.hull(), C.lnlam)
    return out

def _spmm(A, X):
    """dense A times matrix X (dense array, mostly zeros) using a sparse kernel; returns dense float product."""
    import scipy.sparse as sp
    if X.ndim == 1: return A @ X
    XsT = sp.csr_matrix(X.T)
    return np.ascontiguousarray((XsT @ np.ascontiguousarray(A.T)).T)

def _absprod_bound(Y, aY, X, g):
    """upper bound of |Y X| (exact product) using the float product (X sparse-ish)."""
    P = _spmm(Y, X)
    Q = _spmm(aY, np.abs(X))
    return up(up(np.abs(P)*(1+3*u)) + up(up(Q*(1 + 3*g))*(2*g)) + TINY)

def _abs_upper_sp(aY, X, g):
    return up(_spmm(aY, X)*(1 + 3*g)) + TINY

def dense_bounds(Y, sl, ctx):
    """upper bound (componentwise) of |I - Y S| for all S in S0 + D S1 + D^2 S2 + ES, |D|<=h.
    Error bound |fl(AB)-AB| <= gamma_n |A||B| holds for any summation order (sparse kernels included)."""
    n = Y.shape[0]; aY = np.abs(Y); g = gamma(n+2)
    P0 = _spmm(Y, sl['S0'])
    M = up(np.abs(np.eye(n) - P0)*(1+3*u)) + up(_abs_upper_sp(aY, np.abs(sl['S0']), g)*(2*g))
    M = up(M + up(ctx.h*_absprod_bound(Y, aY, sl['S1'], g)))
    M = up(M + up(ctx.h2*_absprod_bound(Y, aY, sl['S2'], g)))
    M = up(M + _abs_upper_sp(aY, sl['ES'].mag(), g))
    return M

def vec_bound(Y, X):
    n = Y.shape[0]; aY = np.abs(Y); g = gamma(n+2); ctx = X.ctx
    b = _absprod_bound(Y, aY, X.c0, g)
    b = up(b + up(ctx.h*_absprod_bound(Y, aY, X.c1, g)))
    b = up(b + up(ctx.h2*_absprod_bound(Y, aY, X.c2, g)))
    return up(b + matmul_abs_upper(aY, X.E.mag()))

def perron_vec(M, b, fac=1.05):
    """float approximation of (I-M)^{-1} b, inflated; returns None if I-M looks singular/indefinite."""
    n = M.shape[0]
    try:
        v = np.linalg.solve(np.eye(n) - M, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(v)) or np.any(v <= 0): return None
    return up(fac*v)

def predictor(Mf, z0, r_lo, rm, r_hi, zl_given=None):
    zm, nf = Mf.newton(z0.copy(), rm, maxit=100)
    if nf > 1e-10: return None
    if zl_given is not None and np.abs(Mf.Phi(zl_given, r_lo)).max() < 1e-11:
        zl, nl = zl_given, 0.0
    else:
        zl, nl = Mf.newton(zm.copy(), r_lo, maxit=100)
    zh, nh = Mf.newton(zm.copy(), r_hi, maxit=100)
    if max(nl, nh) > 1e-10: return None
    hl = rm - r_lo; hh = r_hi - rm
    # quadratic through (-hl,zl),(0,zm),(hh,zh)
    d1 = (zh - zm)/hh; d0 = (zm - zl)/hl
    c2 = (d1 - d0)/(hl + hh); c1 = d0 + c2*hl
    return zm, c1, c2, zl, zh

def _deriv(C, ctx, Zk, Rv, pure, h, n, N):
    sl = slope_af(C, Zk, Rv, want_g=True, pure=pure)
    Y = np.linalg.inv(sl['S0'])
    M2 = dense_bounds(Y, sl, ctx)
    t = sl['t']; Yt = vec_bound(Y, t)
    bb = up(Yt + 1e-12*np.max(Yt) + 1e-300)
    v = perron_vec(M2, bb, 1.05)
    if v is None: return None
    chk = up(Yt + matmul_abs_upper(M2, v))
    if not np.all(chk < v): return None
    eps = matmul_abs_upper(M2, v)                         # |(I-YJ)w| <= M2 |w| <= M2 v
    g_ = gamma(n+2); aY = np.abs(Y)
    w0 = -(Y @ t.c0); w1 = -(Y @ t.c1); w2 = -(Y @ t.c2)
    rad = matmul_abs_upper(aY, np.abs(t.c0))*(2*g_)
    rad = up(rad + up(h*matmul_abs_upper(aY, np.abs(t.c1))*(2*g_)) + up(ctx.h2*matmul_abs_upper(aY, np.abs(t.c2))*(2*g_)))
    rad = up(rad + matmul_abs_upper(aY, t.E.mag()) + eps)
    W = AF(ctx, w0, w1, w2, IV(-rad, rad))
    # adjoint-corrected derivative: g' = s.w = -lam.t + (s - lam J).w,  lam = Y^T s0
    sg = sl['sg']; lam = Y.T @ sg.c0
    aL = np.abs(lam)
    def lprod(Smat):
        P = lam @ Smat; e = matmul_abs_upper(aL[None, :], np.abs(Smat))[0]*(2*g_)
        return P, e
    P0, e0 = lprod(sl['S0']); P1, e1 = lprod(sl['S1']); P2, e2 = lprod(sl['S2'])
    eE = matmul_abs_upper(aL[None, :], sl['ES'].mag())[0]
    rc0 = sg.c0 - P0; rc1 = sg.c1 - P1; rc2 = sg.c2 - P2
    rerr = up(e0 + up(h*e1) + up(ctx.h2*e2) + eE)
    rerr = up(rerr + 2.1*u*(np.abs(rc0) + h*np.abs(rc1) + ctx.h2*np.abs(rc2)))
    Rr = AF(ctx, rc0, rc1, rc2, IV(dn(sg.E.lo - rerr), up(sg.E.hi + rerr)))
    D = af_sum(Rr*W) - af_sum(AF(ctx, lam)*t)
    dI = D.hull()
    return float(dI.lo[0]), float(dI.hi[0]), sl, W

def certify(C, z0, r_lo, r_hi, verbose=False, zl_given=None, rho_min=None):
    Mf = C.Mf; N = C.N; n = 3*N+2
    rm = 0.5*(r_lo + r_hi); h = up(max(rm - r_lo, r_hi - rm)); ctx = AFctx(h)
    pr = predictor(Mf, z0, r_lo, rm, r_hi, zl_given)
    if pr is None: return dict(ok=False, why="newton")
    z, zd, z2, zl, zh = pr
    J = Mf.jac(z, rm).toarray(); Y = np.linalg.inv(J)
    Rv = AF(ctx, np.full(N, rm), np.ones(N))
    Zc = AF(ctx, z, zd, z2)
    base = vec_bound(Y, Phi_af(C, Zc, Rv))
    bm = np.concatenate([[abs(z[0])], np.full(2*N, np.abs(z[1:2*N+1]).max()), np.full(N+1, np.abs(z[2*N+1:]).max())])
    floor = 1e-11*bm + 1e-300
    rho = up(2.0*base + floor)
    if rho_min is not None: rho = np.maximum(rho, rho_min)
    ok = False
    for it in range(10):
        sl = slope_af(C, AF(ctx, z, zd, z2, IV(-rho, rho)), Rv, want_g=False)
        M = dense_bounds(Y, sl, ctx)
        Krad = up(base + matmul_abs_upper(M, rho))
        ratio = np.max(Krad/rho)
        if verbose: print(f"   it{it}: max|YPhi|={base.max():.2e} ratio={ratio:.3f} rowsumM={np.max(M.sum(1)):.2e}")
        if np.all(Krad < rho): ok = True; break
        v = perron_vec(M, base + floor, 1.2)
        if v is None: break
        rho = up(np.maximum(v, 0.5*rho + 0.5*v)) if it > 3 else v
        if rho_min is not None: rho = np.maximum(rho, rho_min)
    if not ok: return dict(ok=False, why=f"krawczyk ratio {ratio:.2f}", z=z, h=h)
    # derivative test on the tube c(r)+[-Krad,Krad]; kinks crossed inside the tube are handled by
    # testing each pure one-sided choice of BR' (valid a.e. in r)
    Zk = AF(ctx, z, zd, z2, IV(-Krad, Krad))
    sL, sF = straddlers(C, Zk)
    if len(sL) + len(sF) > 4: return dict(ok=False, why="too many kinks", z=z, h=h)
    import itertools
    lo_all, hi_all = np.inf, -np.inf; Ws = []
    for combo in itertools.product([0.0, 1.0/C.c], repeat=len(sL)+len(sF)):
        oL = np.full(N, np.nan); oF = np.full(N, np.nan)
        for k, v in zip(list(sL), combo[:len(sL)]): oL[k] = v
        for k, v in zip(list(sF), combo[len(sL):]): oF[k] = v
        pure = (oL, oF) if len(combo) else None
        dd = _deriv(C, ctx, Zk, Rv, pure, h, n, N)
        if dd is None: return dict(ok=False, why="deriv contraction", z=z, h=h)
        lo_all = min(lo_all, dd[0]); hi_all = max(hi_all, dd[1]); sl = dd[2]; Ws.append(dd[3])
    dI = IV(np.array([lo_all]), np.array([hi_all]))
    gh, lnl = sl['g_hull']
    gsum = IV(dn(np.sum(gh.lo) - gamma(N+2)*np.sum(gh.mag())), up(np.sum(gh.hi) + gamma(N+2)*np.sum(gh.mag())))
    gI = gsum*lnl
    return dict(ok=bool(dI.hi[0] < 0), why="" if dI.hi[0] < 0 else "slope>=0", z=z, zd=zd, z2=z2, zl=zl, zh=zh, h=h, rm=rm,
                rho=rho, Krad=Krad, Ws=Ws, dg=(float(dI.lo[0]), float(dI.hi[0])), g=(float(gI.lo), float(gI.hi)), Y=None)
