# Certificate on one r-interval at p = 0 for the INFINITE chain.  Same mathematics as cert_inf.certify_inf
# (finite block N + tail by Newton-Kantorovich + coupling), with one change: success = Krawczyk test + tail nesting
# only (unique zero in the box for every r of the interval); the derivative test is optional (deriv=True) and its
# outcome is recorded, not required.  The growth enclosure is taken over the Krawczyk tube c(r) +- Krad (all r) plus
# the rigorously enclosed tail contribution.
import itertools, numpy as np
from iv import IV, dn, up, u, TINY, gamma, matmul_abs_upper
from af2 import AF, AFctx
import cert3 as C3, cert_inf as CI

def g_enclosure(C, Zk):
    N = C.N
    a, hL, hF, mu, yL, G, eta, bL, e, bF = C3.derived_af(C, Zk)
    K = np.arange(1, N+1)
    w = AF.const(Zk.ctx, C.q + C.p*IV(K.astype(float)))
    terms = (mu[K]*(e*w + C.kap)).hull()
    m = np.sum(terms.mag())
    return IV(np.array([dn(np.sum(terms.lo) - gamma(N+2)*m)]), np.array([up(np.sum(terms.hi) + gamma(N+2)*m)]))*C.lnlam

def certify_p0(C, z0, r_lo, r_hi, deriv=False, verbose=False, rho_min=None):
    Mf = C.Mf; N = C.N; n = 3*N+2
    rm = 0.5*(r_lo + r_hi); h = up(max(rm - r_lo, r_hi - rm)); ctx = AFctx(h)
    pr = CI.predictor_inf(Mf, z0, r_lo, rm, r_hi)
    if pr is None: return dict(ok=False, why="newton")
    z, zd, z2, zl, zh, xt, yt, vm = pr
    Xt = AF(ctx, *xt); Yt = AF(ctx, *yt)
    U4 = CI.uhat(Mf, vm, rm)
    Rv = AF(ctx, np.full(N, rm), np.ones(N)); Rv1 = AF(ctx, [rm], [1.0])
    Zc = AF(ctx, z, zd, z2)
    cpc, why = CI.coupling(C, ctx, Zc, Rv1, r_lo, r_hi, Xt, Yt, U4)
    if cpc is None: return dict(ok=False, why="center " + why, z=z, h=h)
    PhiI = C3.Phi_af(C, Zc, Rv) + CI.place(ctx, n, {N: cpc['addL'], 2*N: cpc['addF'], 3*N: cpc['addB'], 3*N+1: cpc['addN']})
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
        cpb, why = CI.coupling(C, ctx, Zb, Rv1, r_lo, r_hi, Xt, Yt, U4)
        if cpb is None: return dict(ok=False, why="box " + why, z=z, h=h)
        sl = C3.slope_af(C, Zb, Rv, want_g=False)
        CI.augment(sl, cpb, ctx, n)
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
    if not np.all(cpc['R'] <= cpb['Rout']): return dict(ok=False, why="tail centre/box nesting", z=z, h=h)
    Zk = AF(ctx, z, zd, z2, IV(-Krad, Krad))
    gI = g_enclosure(C, Zk) + cpb['gT']
    dg = None; dgwhy = "not run"; Ws = []
    if deriv:
        sL, sF = C3.straddlers(C, Zk)
        if len(sL) + len(sF) > 4: dgwhy = "too many kinks"
        else:
            lo_all, hi_all = np.inf, -np.inf; dgwhy = ""
            for combo in itertools.product([0.0, 1.0/C.c], repeat=len(sL)+len(sF)):
                oL = np.full(N, np.nan); oF = np.full(N, np.nan)
                for k, v in zip(list(sL), combo[:len(sL)]): oL[k] = v
                for k, v in zip(list(sF), combo[len(sL):]): oF[k] = v
                dd = CI._deriv_inf(C, ctx, Zk, Rv, (oL, oF) if len(combo) else None, h, n, N, cpb)
                if dd is None: dgwhy = "deriv contraction"; break
                lo_all = min(lo_all, dd[0]); hi_all = max(hi_all, dd[1]); Ws.append(dd[3])
            if not dgwhy: dg = (float(lo_all), float(hi_all))
    return dict(ok=True, why="", z=z, zd=zd, z2=z2, zl=zl, zh=zh, h=h, rm=rm, rho=rho, Krad=Krad,
                g=(float(gI.lo[0]), float(gI.hi[0])), dg=dg, dgwhy=dgwhy, Ws=Ws, M=Mf.M,
                tailR=[float(x) for x in cpb['R']], tailRout=[float(x) for x in cpb['Rout']],
                tailT=float(cpb['T']), xt=xt, yt=yt, ratio=float(ratio))
