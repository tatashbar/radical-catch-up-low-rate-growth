# Certificate for the INFINITE gap chain.
# Unknowns: the finite block z = (a, x_1..N, y_1..N, mu_0..N) as in cert3, plus the tail (x_s, y_s, mu_s), s > N.
# The tail is eliminated rigorously by tail.py (Newton-Kantorovich in l-infinity with structured bounds), for every
# boundary datum b = (a, x_N, y_N) in the Krawczyk box and every r in the interval.  Its effect on the finite rows:
#   leader row N      : - Csh(x_{N+1} - x_N)                       (absent in the N-truncation)
#   follower row N    : - BR(x_{N+1} - x_N) (y_{N+1} - y_N)          (absent in the N-truncation)
#   balance row N     : + mu_N phi,  phi = (reset flux of the tail)/mu_N in [0, eta_N]
#   normalisation     : + mu_N psi,  psi = (tail mass)/mu_N in [0, T/(1-T)]
#   growth            : + lnlam mu_N chi, chi in [0, chi_hi]
# Their slopes w.r.t. (a, x_N, y_N, mu_N, r) are interval-enclosed (secant/Lipschitz bounds), so the Krawczyk test and
# the derivative test of cert3 apply verbatim to the augmented finite system.
import itertools, numpy as np, scipy.sparse.linalg as spl
from iv import IV, dn, up, u, TINY, gamma, matmul_abs_upper
from af2 import AF, AFctx, af_concat
import cert as CE, cert3 as C3, t3core as T, fastinf as FI, tail as TL

def ivs(lo, hi=None): return IV(np.array([float(lo)]), np.array([float(lo if hi is None else hi)]))

class InfMf:
    """drop-in replacement of t3core.Model for the driver: newton() solves the long chain (length M, adaptive) and
    returns the finite block; the tail of the last solves is cached."""
    def __init__(s, N, p, M0=None):
        s.N = N; s.p = p; s.inner = T.Model(N=N, p=p)
        s.FM = FI.Fast(M0 or 3*N, p); s.cache = {}
        s._sync()
    def _sync(s):
        s.inner.modeL = s.FM.modeL[:s.N+1]; s.inner.modeF = s.FM.modeF[:s.N+1]
    @property
    def modeL(s): return s.FM.modeL
    @property
    def modeF(s): return s.FM.modeF
    @property
    def M(s): return s.FM.M
    def policies(s, z): return s.inner.policies(z)
    def jac(s, z, r): return s.inner.jac(z, r)
    def Phi(s, z, r): return np.ones(1)          # forces predictor() to recompute (never used for claims)
    def _tail_guess(s, z, r):
        N, M = s.N, s.M
        if s.cache:
            rk = min(s.cache, key=lambda k: abs(k - r)); tl, tf = s.cache[rk]
        else:
            tl, tf = np.full(1, z[N]), np.full(1, z[2*N])
        L = M - N
        tl = np.concatenate([tl[:L], np.full(max(0, L - tl.size), tl[-1])])
        tf = np.concatenate([tf[:L], np.full(max(0, L - tf.size), tf[-1])])
        return tl, tf
    def solve(s, z, r, maxit=100):
        N = s.N
        for rep in range(30):
            M = s.M
            tl, tf = s._tail_guess(z, r)
            v = np.concatenate([[z[0]], z[1:N+1], tl, z[N+1:2*N+1], tf])
            try:
                v, nf = s.FM.newton(v, r, maxit=maxit)
            except Exception:
                return z, np.inf, (np.full(1, np.nan), np.full(1, np.nan)), v
            x = v[1:M+1]; y = v[M+1:2*M+1]
            inc = np.maximum(np.abs(np.diff(x)), np.abs(np.diff(y)))
            scale = 1e-13*max(1.0, np.abs(x).max())
            if inc[-1] > scale and nf < 1e-9:
                s.cache[r] = (x[N:].copy(), y[N:].copy()); s.FM.resize(int(1.6*M)); s._sync(); continue
            big = np.nonzero(inc > 0.01*scale)[0]
            last = int(big[-1]) + 1 if big.size else 0
            if last < 0.55*(M - N) + N and M > 3*N:
                newM = max(int(1.25*last) + 50, 3*N)
                if newM < M:
                    s.cache[r] = (x[N:].copy(), y[N:].copy()); s.FM.resize(newM); s._sync(); continue
            break
        if not (np.isfinite(nf) and nf < 1e-6):
            return z, np.inf, (np.full(1, np.nan), np.full(1, np.nan)), v
        try:
            mu = mass_banded(s.FM, v)
        except Exception:
            mu = s.FM.mass(v)
        zf, tail = FI.to_z(v, mu, N, M)
        s.cache[r] = tail
        if len(s.cache) > 8: s.cache.pop(next(iter(s.cache)))
        return zf, nf, tail, v
    def newton(s, z, r, maxit=100):
        zf, nf, tail, v = s.solve(z, r, maxit)
        return zf, nf

def mass_banded(FM, v):
    """same stationary distribution as fastinf.Fast.mass (float, predictor only), via a tridiagonal solve with mu_0=1."""
    from scipy.linalg import solve_banded
    M, p, kap = FM.M, FM.p, FM.kap
    a, x, y, yL, G, eta, bL, csL, e, bF, csF = FM.pol(v)
    j = np.arange(1, M+1)
    outr = eta[j] + kap + e[j]
    upr = np.concatenate([[2*eta[0]], eta[1:M]])          # up-rate from j-1
    dnr = kap + (1-p)*e                                    # down-rate from j (index j)
    ab = np.zeros((3, M))
    ab[1] = outr
    ab[0, 1:] = -dnr[2:M+1]                                # superdiag: row j-1, col j  -> -dn_{j+1}
    ab[2, :-1] = -upr[1:M]                                 # subdiag : row j, col j-1  -> -up_{j-1} (j>=2)
    rhs = np.zeros(M); rhs[0] = upr[0]
    m = solve_banded((1, 1), ab, rhs)
    mu = np.concatenate([[1.0], m])
    return mu/np.sum(mu)

# --------------------------------------------------------------------------------- predictor (finite part + tail)
def predictor_inf(Mf, z0, r_lo, rm, r_hi):
    for rep in range(4):
        zm, nm, tm, vm = Mf.solve(z0.copy(), rm)
        if not nm <= 1e-10: return None
        zl, nl, tl, _ = Mf.solve(zm.copy(), r_lo)
        zh, nh, th, _ = Mf.solve(zm.copy(), r_hi)
        if not max(nm, nl, nh) <= 1e-10: return None
        if tl[0].size == tm[0].size == th[0].size: break
    else:
        return None
    hl = rm - r_lo; hh = r_hi - rm
    def fit(a, b, c):
        d1 = (c - b)/hh; d0 = (b - a)/hl; c2 = (d1 - d0)/(hl + hh); return b, d0 + c2*hl, c2
    z, zd, z2 = fit(zl, zm, zh)
    xt = fit(tl[0], tm[0], th[0]); yt = fit(tl[1], tm[1], th[1])
    return z, zd, z2, zl, zh, xt, yt, vm

def uhat(Mf, v, r):
    """float tail sensitivities: L_hat u = -dF/db for b in (a, xN, yN, r), on the M-chain tail rows."""
    FM = Mf.FM; N = Mf.N; M = FM.M
    J = FM.J(v, r).tocsc()
    idx = np.concatenate([np.arange(N+1, M+1), np.arange(M+N+1, 2*M+1)])
    Jt = J[idx][:, idx].tocsc()
    x = v[1:M+1]; y = v[M+1:2*M+1]
    cols = dict(a=0, xN=N, yN=M+N)
    out = {}
    lu = spl.splu(Jt)
    for k, c in cols.items():
        rhs = -np.asarray(J[idx][:, c].todense()).ravel()
        out[k] = lu.solve(rhs)
    out['r'] = lu.solve(-np.concatenate([x[N:], y[N:]]))
    Tn = M - N
    return {k: (w[:Tn], w[Tn:]) for k, w in out.items()}

def _seminorms(uh):
    d = np.diff(np.concatenate([[0.0], uh]))
    return up(float(np.max(np.abs(uh)))), up(float(np.max(np.abs(d))))

# --------------------------------------------------------------------------------- coupling of the tail into rows N
def coupling(C, ctx, Z, Rv1, r_lo, r_hi, Xt, Yt, U4):
    N = C.N; p = C.p; q = C.q; kap = C.kap
    a = Z[slice(0, 1)]; xN = Z[slice(N, N+1)]; yN = Z[slice(2*N, 2*N+1)]; muN = Z[slice(3*N+1, 3*N+2)]
    H = TL.tail_af(C, ctx, Rv1, a, xN, yN, Xt, Yt, float(C.piL.lo[N]), float(C.piF.hi[N]))
    res = TL.nk(C, H, r_lo, r_hi)
    if not res['ok']: return None, "tail NK: " + res['why']
    Rr = res['R']; K = res['K']; Gm = res['Gamma']
    dx = float(min(Rr[0], Rr[1])); dy = float(min(Rr[2], Rr[3]))
    x1 = H['xN1'] + ivs(-dx, dx); y1 = H['yN1'] + ivs(-dy, dy)
    Lam1 = x1 - xN; D1 = y1 - yN
    addL = -C3.Csh_af(C, Lam1); addF = -(C3.BR_af(C, Lam1)*D1)
    L1 = Lam1.hull(); cbar = CE.BR(C, L1); bbar = CE.dBR(C, L1); Dy = D1.hull()
    # ---- tail slopes sigma (secants of x_{N+1}, y_{N+1} w.r.t. a, xN, yN, r)
    Tn = Xt.c0.size
    e0 = K['e'][0:1]
    one = IV(np.ones(Tn+1)); zer = IV(np.zeros(Tn+1))
    Qb0 = K['Q'][0:1]*CE.dBR(C, K['G'][0:1])
    def first(v0, n=Tn+1):
        lo = np.zeros(n); hi = np.zeros(n); lo[0] = float(v0.lo[0]); hi[0] = float(v0.hi[0]); return IV(lo, hi)
    Xw = IV(np.append(H['Xhull'].lo, H['Xhull'].lo[-1]), np.append(H['Xhull'].hi, H['Xhull'].hi[-1]))
    Yw = IV(np.append(H['Yhull'].lo, H['Yhull'].lo[-1]), np.append(H['Yhull'].hi, H['Yhull'].hi[-1]))
    Xw = TL.widen(Xw, Rr[0]); Yw = TL.widen(Yw, Rr[2])
    Sb = dict(a=(one, one),
              xN=(first(-(e0*q + kap)), zer),
              yN=(first(Qb0*q), first(-(e0*q + kap))),
              r=(Xw, Yw))
    sig = {}; sens = {}
    for k in ('a', 'xN', 'yN', 'r'):
        uh, vh = U4[k]
        F_, G_ = TL.slope_forcing(C, K, uh, vh, Sb[k][0], Sb[k][1])
        eps = TL.mm_up(Gm, np.array([F_, G_]))
        sx = IV(np.array([dn(uh[0] - eps[1])]), np.array([up(uh[0] + eps[1])]))
        sy = IV(np.array([dn(vh[0] - eps[3])]), np.array([up(vh[0] + eps[3])]))
        sig[k] = (sx, sy)
        Uu, Du = _seminorms(uh); Vv, Dv = _seminorms(vh)
        Uu = up(Uu + eps[0]); Du = up(Du + eps[1]); Vv = up(Vv + eps[2]); Dv = up(Dv + eps[3])
        Hs = up(Du + (1.0 if k == 'xN' else 0.0))
        Es = up(up(float(p.hi)*Vv) + up(float(q.hi)*Dv) + (1.0 if k == 'yN' else 0.0))
        sens[k] = (Hs, Es)
    # ---- stationary mass beyond N
    e_rng = (float(np.min(K['e'].lo)), float(np.max(K['e'].hi)))
    eta_hi = float(np.max(K['eta'].hi))
    mt = TL.mass_tail(C, N, cbar, e_rng, eta_hi, sens)
    if mt is None: return None, "mass tail T>=1"
    muI = muN.hull()
    muI = IV(np.maximum(muI.lo, 0.0)*0 + muI.lo, muI.hi)
    phiI = IV(np.array([0.0]), np.array([max(float(cbar.hi[0]), 0.0)]))
    psiI = ivs(0.0, mt['psi']); chiI = ivs(0.0, mt['chi'])
    lnl = C.lnlam
    ent = []                                    # (row, col, IV)
    one1 = ivs(1.0)
    sxa, sya = sig['a']; sxx, syx = sig['xN']; sxy, syy = sig['yN']; sxr, syr = sig['r']
    rL, rF, rB, rN = N, 2*N, 3*N, 3*N+1
    ent += [(rL, 0, -(cbar*sxa)), (rL, N, -(cbar*(sxx - one1))), (rL, 2*N, -(cbar*sxy))]
    ent += [(rF, 0, -(bbar*sxa*Dy) - cbar*sya), (rF, N, -(bbar*(sxx - one1)*Dy) - cbar*syx),
            (rF, 2*N, -(bbar*sxy*Dy) - cbar*(syy - one1))]
    tr = [(rL, -(cbar*sxr)), (rF, -(bbar*sxr*Dy) - cbar*syr)]
    def lip(Kc): return IV(np.array([-Kc]), np.array([Kc]))
    ent += [(rB, rN, phiI), (rN, rN, psiI)]
    for k, col in (('a', 0), ('xN', N), ('yN', 2*N)):
        Kphi, Kpsi, Kchi = mt['K'][k]
        ent += [(rB, col, muI*lip(Kphi)), (rN, col, muI*lip(Kpsi))]
    Kphi, Kpsi, Kchi = mt['K']['r']
    tr += [(rB, muI*lip(Kphi)), (rN, muI*lip(Kpsi))]
    sgc = [(rN, lnl*chiI)] + [(col, lnl*muI*lip(mt['K'][k][2])) for k, col in (('a', 0), ('xN', N), ('yN', 2*N))]
    dgr = lnl*muI*lip(Kchi)
    out = dict(addL=addL, addF=addF, addB=muN*phiI, addN=muN*psiI, gT=lnl*muI*chiI, ent=ent, tr=tr, sgc=sgc,
               dgr=dgr, R=Rr, Rout=res['Rout'], T=mt['T'], it=res['it'])
    return out, ""

def place(ctx, n, items):
    """AF vector of length n, zero except items {row: AF(len 1)} (no arithmetic, exact)."""
    c0 = np.zeros(n); c1 = np.zeros(n); c2 = np.zeros(n); El = np.zeros(n); Eh = np.zeros(n)
    for k, A in items.items():
        c0[k] = A.c0[0]; c1[k] = A.c1[0]; c2[k] = A.c2[0]; El[k] = A.E.lo[0]; Eh[k] = A.E.hi[0]
    return AF(ctx, c0, c1, c2, IV(El, Eh))

def augment(sl, cp, ctx, n):
    """add the coupling slope entries (constant intervals) to a slope dict from cert3.slope_af (in place)."""
    S0 = sl['S0']; ES = sl['ES']
    lo = ES.lo.copy(); hi = ES.hi.copy()
    for (r, c, v) in cp['ent']:
        m = float(0.5*v.lo[0] + 0.5*v.hi[0]); old = S0[r, c]; new = old + m
        err = up(2.1*u*abs(new)) + TINY
        S0[r, c] = new
        lo[r, c] = dn(dn(lo[r, c] + dn(v.lo[0] - m)) - err)
        hi[r, c] = up(up(hi[r, c] + up(v.hi[0] - m)) + err)
    sl['ES'] = IV(lo, hi)
    if 't' in sl:
        sl['t'] = sl['t'] + place(ctx, n, {r: AF.const(ctx, v) for (r, v) in cp['tr']})
    if 'sg' in sl:
        sl['sg'] = sl['sg'] + place(ctx, n, {c: AF.const(ctx, v) for (c, v) in cp['sgc']})
    return sl

def _deriv_inf(C, ctx, Zk, Rv, pure, h, n, N, cp):
    sl = C3.slope_af(C, Zk, Rv, want_g=True, pure=pure)
    augment(sl, cp, ctx, n)
    Y = np.linalg.inv(sl['S0'])
    M2 = C3.dense_bounds(Y, sl, ctx)
    t = sl['t']; Yt = C3.vec_bound(Y, t)
    bb = up(Yt + 1e-12*np.max(Yt) + 1e-300)
    v = C3.perron_vec(M2, bb, 1.05)
    if v is None: return None
    chk = up(Yt + matmul_abs_upper(M2, v))
    if not np.all(chk < v): return None
    eps = matmul_abs_upper(M2, v)
    g_ = gamma(n+2); aY = np.abs(Y)
    w0 = -(Y @ t.c0); w1 = -(Y @ t.c1); w2 = -(Y @ t.c2)
    rad = matmul_abs_upper(aY, np.abs(t.c0))*(2*g_)
    rad = up(rad + up(h*matmul_abs_upper(aY, np.abs(t.c1))*(2*g_)) + up(ctx.h2*matmul_abs_upper(aY, np.abs(t.c2))*(2*g_)))
    rad = up(rad + matmul_abs_upper(aY, t.E.mag()) + eps)
    W = AF(ctx, w0, w1, w2, IV(-rad, rad))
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
    D = C3.af_sum(Rr*W) - C3.af_sum(AF(ctx, lam)*t)
    dI = D.hull() + cp['dgr']                    # explicit r-dependence of the tail growth term
    return float(dI.lo[0]), float(dI.hi[0]), sl, W

def certify_inf(C, z0, r_lo, r_hi, verbose=False, zl_given=None, rho_min=None):
    Mf = C.Mf; N = C.N; n = 3*N+2
    rm = 0.5*(r_lo + r_hi); h = up(max(rm - r_lo, r_hi - rm)); ctx = AFctx(h)
    pr = predictor_inf(Mf, z0, r_lo, rm, r_hi)
    if pr is None: return dict(ok=False, why="newton")
    z, zd, z2, zl, zh, xt, yt, vm = pr
    Xt = AF(ctx, *xt); Yt = AF(ctx, *yt)
    U4 = uhat(Mf, vm, rm)
    Rv = AF(ctx, np.full(N, rm), np.ones(N)); Rv1 = AF(ctx, [rm], [1.0])
    Zc = AF(ctx, z, zd, z2)
    cpc, why = coupling(C, ctx, Zc, Rv1, r_lo, r_hi, Xt, Yt, U4)
    if cpc is None: return dict(ok=False, why="center " + why, z=z, h=h)
    PhiI = C3.Phi_af(C, Zc, Rv) + place(ctx, n, {N: cpc['addL'], 2*N: cpc['addF'], 3*N: cpc['addB'], 3*N+1: cpc['addN']})
    J = Mf.jac(z, rm).toarray()
    for (r, c, v) in cpc['ent']: J[r, c] += float(0.5*v.lo[0] + 0.5*v.hi[0])
    Y = np.linalg.inv(J)
    base = C3.vec_bound(Y, PhiI)
    bm = np.concatenate([[abs(z[0])], np.full(2*N, np.abs(z[1:2*N+1]).max()), np.full(N+1, np.abs(z[2*N+1:]).max())])
    floor = 1e-11*bm + 1e-300
    rho = up(2.0*base + floor)
    if rho_min is not None: rho = np.maximum(rho, rho_min)
    ok = False; ratio = np.inf; cpb = None
    for it in range(10):
        Zb = AF(ctx, z, zd, z2, IV(-rho, rho))
        cpb, why = coupling(C, ctx, Zb, Rv1, r_lo, r_hi, Xt, Yt, U4)
        if verbose: print('   rho a,xN,yN', rho[0], rho[N], rho[2*N], 'base', base[0], base[N], base[2*N], why)
        if cpb is None: return dict(ok=False, why="box " + why, z=z, h=h)
        sl = C3.slope_af(C, Zb, Rv, want_g=False)
        augment(sl, cpb, ctx, n)
        M = C3.dense_bounds(Y, sl, ctx)
        Krad = up(base + matmul_abs_upper(M, rho))
        ratio = np.max(Krad/rho)
        if verbose: print(f"   it{it}: max|YPhi|={base.max():.2e} ratio={ratio:.3f} tailR={cpb['R']}")
        if np.all(Krad < rho): ok = True; break
        v = C3.perron_vec(M, base + floor, 1.2)
        if v is None: break
        rho = up(np.maximum(v, 0.5*rho + 0.5*v)) if it > 3 else v
        if rho_min is not None: rho = np.maximum(rho, rho_min)
    if not ok: return dict(ok=False, why=f"krawczyk ratio {ratio:.2f}", z=z, h=h)
    # the centre tail (inside its R-ball) is the box tail map's value: needs centre R <= box Rout (uniqueness ball)
    if not np.all(cpc['R'] <= cpb['Rout']): return dict(ok=False, why="tail centre/box nesting", z=z, h=h)
    Zk = AF(ctx, z, zd, z2, IV(-Krad, Krad))
    sL, sF = C3.straddlers(C, Zk)
    if len(sL) + len(sF) > 4: return dict(ok=False, why="too many kinks", z=z, h=h)
    lo_all, hi_all = np.inf, -np.inf; Ws = []
    for combo in itertools.product([0.0, 1.0/C.c], repeat=len(sL)+len(sF)):
        oL = np.full(N, np.nan); oF = np.full(N, np.nan)
        for k, v in zip(list(sL), combo[:len(sL)]): oL[k] = v
        for k, v in zip(list(sF), combo[len(sL):]): oF[k] = v
        pure = (oL, oF) if len(combo) else None
        dd = _deriv_inf(C, ctx, Zk, Rv, pure, h, n, N, cpb)      # cpb: box >= tube, so its entries are valid
        if dd is None: return dict(ok=False, why="deriv contraction", z=z, h=h)
        lo_all = min(lo_all, dd[0]); hi_all = max(hi_all, dd[1]); sl = dd[2]; Ws.append(dd[3])
    gh, lnl = sl['g_hull']
    gsum = IV(dn(np.sum(gh.lo) - gamma(N+2)*np.sum(gh.mag())), up(np.sum(gh.hi) + gamma(N+2)*np.sum(gh.mag())))
    gI = gsum*lnl + cpb['gT']
    return dict(ok=bool(hi_all < 0), why="" if hi_all < 0 else "slope>=0", z=z, zd=zd, z2=z2, zl=zl, zh=zh, h=h, rm=rm,
                rho=rho, Krad=Krad, Ws=Ws, dg=(float(lo_all), float(hi_all)), g=(float(gI.lo[0]), float(gI.hi[0])),
                M=Mf.M, tailR=[float(x) for x in cpb['R']], tailRout=[float(x) for x in cpb['Rout']],
                tailT=float(cpb['T']), xt=xt, yt=yt)
