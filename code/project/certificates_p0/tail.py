# Rigorous treatment of the gap chain beyond the finite block (gaps s > N).
#
# Notation (relative values, as in t3core): x_s = L_s - V0 (leader), y_s = F_s - V0 (follower), a = r V0.
# Tail rows, s >= N+1 (identical in form to the finite rows):
#   leader   l_s = a + r x_s - pi_s - Csh(x_{s+1}-x_s) - (kap+(1-p) e_s)(x_{s-1}-x_s) + p e_s x_s
#   follower f_s = a + r y_s - pi_{-s} - eta_s (y_{s+1}-y_s) - kap (y_{s-1}-y_s) - Csh(G_s)
#   e_s = BR(G_s), G_s = (1-p) y_{s-1} - y_s,   eta_s = BR(x_{s+1}-x_s).
# Boundary data b = (a, x_N, y_N) come from the finite block.  Profits for s > N are only used through the
# enclosures pi_s in [pi_N, 1], pi_{-s} in [0, pi_{-N}] (uses that the LMS profits are monotone in the gap).
#
# Approximate tail: tau_hat = float solution of the M-truncated chain on N+1..M, continued as a constant for s > M.
# Structured linear bound (Lemma S): for every slope operator S of the tail system whose
# coefficients lie in the class ranges computed below, and every bounded (u,v) with S(u,v) = (f,g),
#   (U, Du, V, Dv) <= Gamma (sup|f|, sup|g|),
# where U = sup|u_s|, Du = sup|u_s-u_{s-1}| (u_N := 0), and V, Dv likewise for v.
# Newton-Kantorovich (Lemma T): T(w) = w - L^{-1} F(tau_hat+w) maps the ball {|w| <= R (componentwise in the
# four seminorms)} into itself and contracts there if Gamma res + Gamma Theta(R) R < R.
import numpy as np
from iv import IV, dn, up, u, TINY, gamma
from af2 import AF, AFctx, af_concat
import cert as CE
from cert3 import BR_af, Csh_af

def ivs(x):  # scalar float -> degenerate IV
    return IV(np.asarray(x, float))

def upv(x): return up(np.asarray(x, float))

def tail_af(C, ctx, R, a, xN, yN, Xt, Yt, piN_lo, piFN_hi):
    """AF residual of the tail rows s=N+1..M and the representative row s>M.  Returns dict of hulls."""
    T = Xt.c0.size
    q = C.q; p = C.p; kap = C.kap
    xprev = af_concat([xN, Xt[slice(0, T-1)]]); yprev = af_concat([yN, Yt[slice(0, T-1)]])
    xnext = af_concat([Xt[slice(1, T)], Xt[slice(T-1, T)]]); ynext = af_concat([Yt[slice(1, T)], Yt[slice(T-1, T)]])
    Lam = xnext - Xt                      # Lambda_{s+1}, s=N+1..M  (0 at M)
    G = yprev*q - Yt                      # G_s
    e = BR_af(C, G); eta = BR_af(C, Lam)
    piL = AF.const(ctx, IV(piN_lo, 1.0)); piF = AF.const(ctx, IV(0.0, piFN_hi))
    lead = a + R*Xt - piL - Csh_af(C, Lam) - (e*q + kap)*(xprev - Xt) + e*p*Xt
    fol = a + R*Yt - piF - eta*(ynext - Yt) - (yprev - Yt)*kap - Csh_af(C, G)
    xM = Xt[slice(T-1, T)]; yM = Yt[slice(T-1, T)]
    Ginf = yM*(-p); einf = BR_af(C, Ginf)
    lead_inf = a + (R + einf*p)*xM - piL
    fol_inf = a + R*yM - piF - Csh_af(C, Ginf)
    Q = Xt - xprev*q                      # Q_s = x_s - (1-p) x_{s-1}
    Dl = Yt - ynext                       # Delta_{s+1} = y_s - y_{s+1}
    H = dict(Lam=Lam.hull(), G=G.hull(), Q=Q.hull(), Dl=Dl.hull(),
             Ginf=Ginf.hull(), Qinf=(xM*p).hull(),
             lead=lead.hull(), fol=fol.hull(), lead_inf=lead_inf.hull(), fol_inf=fol_inf.hull(),
             xN1=Xt[slice(0, 1)], yN1=Yt[slice(0, 1)], Lam0=(Xt[slice(0, 1)] - xN).hull(),
             Xhull=Xt.hull(), Yhull=Yt.hull())
    Fres = max(float(np.max(H['lead'].mag())), float(np.max(H['lead_inf'].mag())))
    Gres = max(float(np.max(H['fol'].mag())), float(np.max(H['fol_inf'].mag())))
    H['Fres'] = up(Fres); H['Gres'] = up(Gres)
    return H

def widen(X, d): return IV(dn(X.lo - d), up(X.hi + d))

def class_ranges(C, H, Rr, r_lo, r_hi):
    """per-s interval ranges of the operator coefficients over the ball of radii Rr=(U,Du,V,Dv), s=N+1..M plus
    the representative row s>M (appended last)."""
    U, Du, V, Dv = Rr
    p = C.p; q = C.q
    dG = upv(up(p.hi*V) + up(q.hi*Dv))
    dQ = upv(up(p.hi*U) + up(q.hi*Du))
    G = IV(np.append(H['G'].lo, H['Ginf'].lo), np.append(H['G'].hi, H['Ginf'].hi))
    Lam = IV(np.append(H['Lam'].lo, 0.0), np.append(H['Lam'].hi, 0.0))
    Q = IV(np.append(H['Q'].lo, H['Qinf'].lo), np.append(H['Q'].hi, H['Qinf'].hi))
    Dl = IV(np.append(H['Dl'].lo, 0.0), np.append(H['Dl'].hi, 0.0))
    Gw = widen(G, dG); Lw = widen(Lam, Du); Qw = widen(Q, dQ); Dw = widen(Dl, Dv)
    e = CE.BR(C, Gw); eta = CE.BR(C, Lw)
    Gkink = (Gw.lo <= 0) | (Gw.hi >= C.ceb)
    Lkink = (Lw.lo <= 0) | (Lw.hi >= C.ceb)
    r = IV(r_lo, r_hi)
    m = r + p*e
    den = r + C.kap + e                    # beta + m
    return dict(e=e, eta=eta, Q=Qw, Dl=Dw, m=m, den=den, Gkink=Gkink, Lkink=Lkink, G=Gw, Lam=Lw)

def gamma_matrix(K):
    """Gamma bound from class ranges K.  Returns (Gamma 4x2 upper bounds, info) or (None, why)."""
    m_min = float(np.min(K['m'].lo)); den_min = float(np.min(K['den'].lo))
    if not (m_min > 0 and den_min > 0): return None, "margin"
    k1 = up(1.0/den_min)
    k2 = float(np.max(up(K['m'].hi/K['den'].lo)))
    gh = float(np.max(up(K['eta'].hi/K['den'].lo)))
    if not gh < 1: return None, f"ghat {gh}"
    qmax = up(float(np.max(K['Q'].mag()))*1.0)        # times b <= 1/c with c = 1
    dbm = up(float(np.max(K['Dl'].mag()))*1.0)
    p = 1.0 - 0.0
    pp = float(up(np.float64(0)+0)) if False else None
    return (m_min, k1, k2, gh, qmax, dbm), None

def build_K(consts, C):
    m_min, k1, k2, gh, qmax, dbm = consts
    p = float(C.p.hi); q = float(C.q.hi)
    im = up(1.0/m_min); ig = up(1.0/dn(1.0 - gh))
    K0 = np.zeros((4, 2)); K1 = np.zeros((4, 4))
    K0[0, 0] = im; K0[1, 0] = up(k1*ig); K0[2, 1] = im; K0[3, 1] = up(k1*ig)
    K1[0, 2] = up(up(qmax*p)*im); K1[0, 3] = up(up(qmax*q)*im)
    K1[1, 0] = up(k2*ig); K1[1, 2] = up(up(up(k1*qmax)*p)*ig); K1[1, 3] = up(up(up(k1*qmax)*q)*ig)
    K1[2, 1] = up(dbm*im)
    K1[3, 1] = up(up(k1*dbm)*ig); K1[3, 2] = up(k2*ig)
    return K0, K1

def mm_up(A, B):
    """upper bound of A@B for nonnegative float arrays."""
    return up(up(A @ B)*(1 + 4*u*max(A.shape[-1], 1))) + TINY

def solve_gamma(K0, K1):
    """X >= K0 + K1 X with X >= 0 implies (I-K1)^{-1}K0 <= X when rho(K1) < 1 (checked by a positive vector)."""
    X = K0.copy()
    for _ in range(200):
        Xn = up(K0 + mm_up(K1, X))
        if np.all(Xn <= X*(1+1e-12)): break
        X = Xn
    try: vv = np.linalg.solve(np.eye(4) - K1, np.ones(4))
    except np.linalg.LinAlgError: return None
    if not np.all(vv > 0): return None
    X = up(X + 1e-7*np.max(X, axis=0)[None, :]*vv[:, None]) + 1e-280
    ok = np.all(up(K0 + mm_up(K1, X)) <= X)
    # spectral radius < 1: positive vector vv with K1 vv < vv (vv = float (I-K1)^{-1} 1)
    ok = ok and np.all(mm_up(K1, vv) < vv)
    return (X if ok else None)

def theta_matrix(C, K, Rr):
    """2x4 bound of the coefficient differences (L(tau_hat) - S) acting on (U,Du,V,Dv)."""
    U, Du, V, Dv = Rr
    p = float(C.p.hi); q = float(C.q.hi)
    de = up(up(p*V) + up(q*Dv))        # |delta e| <= (pV + (1-p)Dv)/c, c = 1
    dg = up(Du)                        # |delta eta| <= Du/c
    dQb = up(up(p*U) + up(q*Du))
    if np.any(K['Gkink']): dQb = up(dQb + float(np.max(K['Q'].mag()[K['Gkink']])))
    dDb = up(Dv)
    if np.any(K['Lkink']): dDb = up(dDb + float(np.max(K['Dl'].mag()[K['Lkink']])))
    Th = np.zeros((2, 4))
    Th[0] = [up(p*de), up(de + dg), up(p*dQb), up(q*dQb)]
    Th[1] = [0.0, dDb, up(p*de), up(de + dg)]
    return Th

def nk_holds(C, H, r_lo, r_hi, res, Rr):
    """the Newton-Kantorovich inequality Gamma res + Gamma Theta(R) R < R at radii Rr (all bounds rigorous)."""
    K = class_ranges(C, H, Rr, r_lo, r_hi)
    consts, why = gamma_matrix(K)
    if consts is None: return False
    K0, K1 = build_K(consts, C)
    Gm = solve_gamma(K0, K1)
    if Gm is None: return False
    Th = theta_matrix(C, K, Rr)
    new = up(mm_up(Gm, res) + mm_up(mm_up(Gm, Th), Rr))
    return bool(np.all(new < Rr))

def outer_radius(C, H, r_lo, r_hi, res, Rin):
    """largest Rin*f (f = 4^k, k <= 12) for which the NK inequality still holds: the Newton map is then a contraction
    of that larger ball too, so the tail solution (which lies in the Rin-ball) is unique in the larger ball."""
    best = Rin
    for k in range(1, 13):
        Rt = up(Rin*4.0**k)
        if np.any(Rt > 1e2) or not nk_holds(C, H, r_lo, r_hi, res, Rt): break
        best = Rt
    return best

def nk(C, H, r_lo, r_hi, R0=None, verbose=False):
    """Newton-Kantorovich for the tail.  Returns dict(ok, R=(U,Du,V,Dv), Gamma, K) ."""
    res = np.array([H['Fres'], H['Gres']])
    Rr = R0 if R0 is not None else np.full(4, 1e-300)
    for it in range(40):
        K = class_ranges(C, H, Rr, r_lo, r_hi)
        consts, why = gamma_matrix(K)
        if consts is None: return dict(ok=False, why=why)
        K0, K1 = build_K(consts, C)
        Gm = solve_gamma(K0, K1)
        if Gm is None: return dict(ok=False, why="gamma (spectral radius)")
        Th = theta_matrix(C, K, Rr)
        new = up(mm_up(Gm, res) + mm_up(mm_up(Gm, Th), Rr))
        if verbose: print("   nk", it, Rr, new)
        if it > 0 and np.all(new < Rr):
            Rout = outer_radius(C, H, r_lo, r_hi, res, Rr)
            return dict(ok=True, R=Rr, Rout=Rout, Gamma=Gm, K=K, consts=consts, Theta=Th, it=it)
        Rr = up(np.maximum(new*1.5, Rr*1.1) + 1e-300)
        if np.any(Rr > 1e3): break
    return dict(ok=False, why="nk radii")

# ------------------------------------------------------------------ slopes of x_{N+1}, y_{N+1} w.r.t. (a, xN, yN, r)
def slope_forcing(C, K, uh, vh, Sb_lead, Sb_fol):
    """interval enclosure of (S uhat + S_b) over the class, per row; uhat, vhat float arrays on N+1..M (constant beyond);
    Sb_lead/Sb_fol: IV arrays (rows N+1..M and one representative row > M)."""
    T = uh.size
    p = C.p; q = C.q
    up_ = np.concatenate([[0.0], uh]); vp_ = np.concatenate([[0.0], vh])      # index 0 <-> s=N (=0)
    # rows s=N+1..M and s>M (constant continuation)
    uprev = np.append(up_[:T], uh[-1]); ucur = np.append(uh, uh[-1]); unext = np.append(np.append(uh[1:], uh[-1]), uh[-1])
    vprev = np.append(vp_[:T], vh[-1]); vcur = np.append(vh, vh[-1]); vnext = np.append(np.append(vh[1:], vh[-1]), vh[-1])
    d = IV(ucur) - IV(uprev); dn_ = IV(unext) - IV(ucur)
    dv = IV(vcur) - IV(vprev); dvn = IV(vnext) - IV(vcur)
    m = K['m']; den = K['den']; eta = K['eta']
    Qb = K['Q']*CE.dBR(C, K['G'])          # Q_s * (secant slope of BR at G_s): exact piece or [0,1/c] at a kink
    Db = K['Dl']*CE.dBR(C, K['Lam'])
    crossx = Qb*(q*IV(vprev) - IV(vcur))
    lead = m*IV(uprev) + den*d - eta*dn_ + crossx + Sb_lead
    fol = m*IV(vprev) + den*dv - eta*dvn + Db*dn_ + Sb_fol
    return up(float(np.max(lead.mag()))), up(float(np.max(fol.mag())))

def tail_slopes(C, K, Gm, U4):
    """U4: dict name -> (uhat, vhat, Sb_lead IV, Sb_fol IV).  Returns dict name -> (sig_x IV, sig_y IV, eps radii)."""
    out = {}
    for name, (uh, vh, Sl, Sf) in U4.items():
        F, G = slope_forcing(C, K, uh, vh, Sl, Sf)
        eps = mm_up(Gm, np.array([F, G]))
        sx = IV(dn(uh[0] - eps[1]), up(uh[0] + eps[1]))
        sy = IV(dn(vh[0] - eps[3]), up(vh[0] + eps[3]))
        out[name] = (sx, sy, eps, F, G)
    return out

# ------------------------------------------------------------------ stationary mass beyond N
def mass_tail(C, N, etaN, e_rng, eta_hi, sens):
    """etaN: IV of eta_N; e_rng: (e_lo, e_hi) over s > N; eta_hi: sup eta_s over s > N;
    sens: dict name -> (H_i, E_i) effort sensitivities.  Returns bounds (all for mu_N >= 0, linear in mu_N)."""
    p = float(C.p.hi); pl = float(C.p.lo); kap_lo = float(C.kap.lo); kap_hi = float(C.kap.hi)
    e_lo, e_hi = e_rng
    etamax = max(float(np.max(etaN.hi)), eta_hi)
    dn_min = dn(kap_lo + dn((1 - p)*e_lo)); dn_max = up(kap_hi + up((1 - pl)*e_hi))
    T = up(etamax/dn_min)
    if not T < 1: return None
    dd = dn(kap_lo + e_lo)
    lam = up(etamax*dn_max/dn(dd*dd))
    if not lam < 1: return None
    A0 = up(1 - pl + p*N)
    omT = dn(1 - T)
    psi = up(T/omT)
    chi = up(up((kap_hi + e_hi*A0)*T/omT) + up(e_hi*p*T/dn(omT*omT)))
    out = dict(T=T, psi=psi, chi=chi, K={})
    for name, (Hs, Es) in sens.items():
        Td = up(up(Hs/dd + up(etamax/dn(dd*dd))*(Hs + Es*(1 + T)))/dn(1 - lam))
        Kphi = up(Hs + Td*dn_max + T*Es)
        Kpsi = up(Td/dn(omT*omT))
        Kchi = up(Td*up((kap_hi + e_hi*A0)/dn(omT*omT) + e_hi*p*(1 + T)/dn(omT**3)) + Es*up(A0*T/omT + p*T/dn(omT*omT)))
        out['K'][name] = (Kphi, Kpsi, Kchi)
    return out
