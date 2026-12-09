# Driver with kink crossings: certify g(.,p) strictly decreasing on [0, Theta*p] (N-truncated model).
# usage: OPENBLAS_NUM_THREADS=1 python3 run_cert2.py p_str N Theta [c]
import sys, json, time, numpy as np
import cert as CE, cert3 as C3
from iv import IV, dn, up

def cpoly(R, r):
    d = IV(r) - IV(R['rm'])
    return IV(R['z']) + d*IV(R['zd']) + d*d*IV(R['z2'])

def glue_ok(A, B, r):
    """the zero certified by B at r (in cB(r)+-KradB) lies in A's uniqueness box cA(r)+-rhoA."""
    cA = cpoly(A, r); cB = cpoly(B, r)
    lo = dn(cB.lo - B['Krad']); hi = up(cB.hi + B['Krad'])
    return bool(np.all(lo > dn(cA.lo - A['rho'])) and np.all(hi < up(cA.hi + A['rho'])))

def tube_in_box(A, B, return_m=False):
    """same interval (same rm,h): for every r, cA(r)+-KradA inside cB(r)+-rhoB."""
    from af2 import AF, AFctx
    ctx = AFctx(A['h'])
    D = AF(ctx, A['z'] - B['z'], A['zd'] - B['zd'], A['z2'] - B['z2'])
    # rounding of the subtractions: relative 2u
    H = D.hull(); err = up(2.2e-16*(np.abs(A['z']) + np.abs(B['z']) + A['h']*(np.abs(A['zd']) + np.abs(B['zd']))
                                    + A['h']**2*(np.abs(A['z2']) + np.abs(B['z2'])))) + 1e-300
    m = up(np.maximum(np.abs(H.lo), np.abs(H.hi)) + err + A['Krad'])
    if return_m: return m
    return bool(np.all(m < B['rho']))

def ycomp(C, kind, k):
    """row vector a with y = a.z (k is index in yL (s=k) or G (s=k+1))."""
    N = C.N; n = 3*N+2; a_lo = np.zeros(n); a_hi = np.zeros(n)
    if kind == 'L':   # yL_s = hL_{s+1}-hL_s, s=k
        s = k; a_lo[s+1] = a_hi[s+1] = 1.0
        if s >= 1: a_lo[s] = a_hi[s] = -1.0
    else:             # G_s = (1-p) hF_{s-1} - hF_s, s=k+1
        s = k+1; a_lo[N+s] = a_hi[N+s] = -1.0
        if s >= 2: a_lo[N+s-1] = C.q.lo; a_hi[N+s-1] = C.q.hi
    return IV(a_lo, a_hi)

def ival_dot(a, X):
    P = a*X; n = P.lo.size
    from iv import gamma
    e = gamma(n+1)*np.sum(P.mag()) + 1e-300
    return IV(dn(np.sum(P.lo) - e), up(np.sum(P.hi) + e))

def y_at(C, R, r, kind, k):
    c = cpoly(R, r); Z = IV(dn(c.lo - R['Krad']), up(c.hi + R['Krad']))
    return ival_dot(ycomp(C, kind, k), Z)

def dy_hull(C, R, kind, k):
    a = ycomp(C, kind, k); out = None
    for W in R['Ws']:
        H = W.hull(); d = ival_dot(a, H)
        out = d if out is None else out.hull(d)
    return out

def regimes(C, z):
    Mf = C.Mf; N = C.N
    yL, G, eta, e = Mf.policies(z)
    f = lambda y: np.where(y <= 0, 3, np.where(y >= C.ceb, 2, 1))
    return f(yL[0:N]), f(G[1:N+1])

class Runner:
    def __init__(s, p_str, N, Theta, c=1.0):
        s.p = float(p_str); s.C = CE.Consts(p_str, N, c=c); s.N = N; s.Theta = Theta; s.c = c; s.p_str = p_str
        import contin as CO
        s.z = CO.branch(s.C.Mf, [0.0])[0.0]
        s.log = []; s.prev = None; s.t0 = time.time(); s.nfail = 0; s.ncross = 0
    def record(s, res, r, r_hi, kind="normal"):
        s.log.append(dict(r_lo=r, r_hi=r_hi, theta_lo=r/s.p, theta_hi=r_hi/s.p, dg=res['dg'], g=res['g'], kind=kind))
        if len(s.log) % 25 == 0: s.save(partial=True)
        print(f"[{time.time()-s.t0:7.1f}s] {kind:8s} theta [{r/s.p:.6f},{r_hi/s.p:.6f}] g in [{res['g'][0]:.6f},{res['g'][1]:.6f}] dg/dr in [{res['dg'][0]:.4g},{res['dg'][1]:.4g}]", flush=True)
    def normal_to(s, r, r_target, w):
        """certify [r, r_target] with natural modes; returns final w."""
        C = s.C
        while r < r_target:
            r_hi = min(r + w, r_target)
            res = C3.certify(C, s.z, r, r_hi, zl_given=(s.prev['zh'] if s.prev is not None else None))
            ok = res['ok']
            if ok and s.prev is not None:
                ok = glue_ok(s.prev, res, r) or glue_ok(res, s.prev, r)
                if not ok: res['why'] = 'glue'
            if not ok:
                s.nfail += 1
                # kink crossing inside?
                cr = s.find_crossing(r, r_hi)
                if cr is not None:
                    return r, w, cr
                w = 0.5*(r_hi - r)
                if w < 1e-7*s.p: raise RuntimeError(f"stuck at theta={r/s.p}: {res['why']}")
                continue
            s.record(res, r, r_hi); s.prev = res; s.z = res['zh']; r = r_hi; w = 1.4*(r_hi - s.log[-1]['r_lo'])
        return r, w, None
    def find_crossing(s, r0, r1):
        Mf = s.C.Mf; N = s.N
        z0 = s.prev['zh'] if s.prev is not None else s.z
        z1, nf = Mf.newton(z0.copy(), r1, maxit=100)
        R0 = regimes(s.C, z0); R1 = regimes(s.C, z1)
        chg = [('L', k, R0[0][k], R1[0][k]) for k in np.nonzero(R0[0] != R1[0])[0]] + \
              [('F', k, R0[1][k], R1[1][k]) for k in np.nonzero(R0[1] != R1[1])[0]]
        if not chg: return None
        def yk(z, kind, k):
            yL, G, eta, e = Mf.policies(z)
            return yL[k] if kind == 'L' else G[k+1]
        roots = []
        for (kind, k, ra, rb) in chg:
            thr = s.C.ceb if 2 in (ra, rb) else 0.0
            a, b, za = r0, r1, z0; fa = yk(z0, kind, k) - thr
            for _ in range(80):
                m = 0.5*(a+b); zm, _ = Mf.newton(za.copy(), m, maxit=100)
                fm = yk(zm, kind, k) - thr
                if np.sign(fm) == np.sign(fa): a, za, fa = m, zm, fm
                else: b = m
                if b - a < 1e-14*max(s.p, b): break
            roots.append((0.5*(a+b), (kind, k, ra, rb)))
        roots.sort()
        first = roots[0][0]
        grp = [c for (rt, c) in roots if rt - first < 1e-9*s.p]
        return (first, grp)
    def cross(s, rstar, chg, delta):
        """Overlap [r_d,r_c] around the kink: certify the smooth systems A (left piece forced) and B (right piece)
        on the same interval; localise the root r* of phi_A = y_k(z_A)-thr; check z_A(r*) lies in B's uniqueness box;
        check phi_A, phi_B strictly monotone (derivative enclosures).  Then the MPE branch is z_A on [r_d,r*],
        z_B on [r*,r_c], continuous, and g decreases on both pieces."""
        C = s.C; Mf = C.Mf; N = s.N
        if len(chg) != 1: raise RuntimeError(f"simultaneous kinks at theta={rstar/s.p}: {chg}")
        kind, k, regA, regB = chg[0]
        r_d = rstar - delta; r_c = rstar + delta
        def setmode(v):
            if kind == 'L': Mf.modeL[k] = v
            else: Mf.modeF[k+1] = v
        setmode(regA); A = C3.certify(C, s.z, r_d, r_c, zl_given=s.prev['zh'] if s.prev is not None else None)
        zB0 = A.get('zh', s.z)
        setmode(regB); B = C3.certify(C, zB0, r_d, r_c)
        setmode(0)
        if not (A['ok'] and B['ok']): return False, f"overlap certify A:{A['why']} B:{B['why']}"
        thr = C.ceb if 2 in (regA, regB) else 0.0
        # direction of crossing (increasing y if going into the cap or out of the zero piece)
        sgn = 1.0 if (regA, regB) in ((1, 2), (3, 1), (3, 2)) else -1.0
        for R in (A, B):
            dy = dy_hull(C, R, kind, k)
            if not ((dy.lo > 0) if sgn > 0 else (dy.hi < 0)): return False, f"phi not monotone {dy}"
        # localise r*: phi_A(Delta) = a.(cA(Delta)) +- a.KradA
        a = ycomp(C, kind, k)
        def phiA(dl):
            c = cpoly(A, A['rm'] + 0.0) if False else None
            d = IV(dl)
            cz = IV(A['z']) + d*IV(A['zd']) + d*d*IV(A['z2'])
            Z = IV(dn(cz.lo - A['Krad']), up(cz.hi + A['Krad']))
            return ival_dot(a, Z) - thr
        # float root of phi0 + D phi1 + D^2 phi2
        f0 = float(ival_dot(a, IV(A['z'])).mid() - thr); f1 = float(ival_dot(a, IV(A['zd'])).mid())
        dc = -f0/f1
        eps = max(1e-12*A['h'], 1e-30)
        found = False
        for _ in range(40):
            lo_, hi_ = phiA(dc - eps), phiA(dc + eps)
            if sgn > 0: good = (lo_.hi < 0) and (hi_.lo > 0)
            else: good = (lo_.lo > 0) and (hi_.hi < 0)
            if good and abs(dc) + eps <= A['h']: found = True; break
            eps *= 3.0
        if not found: return False, "root of phi_A not localised"
        I = IV(dn(dc - eps), up(dc + eps))
        Dz = IV(A['z']) - IV(B['z']) + I*(IV(A['zd']) - IV(B['zd'])) + I*I*(IV(A['z2']) - IV(B['z2']))
        m = up(Dz.mag() + A['Krad'])
        if not np.all(m < B['rho']):
            setmode(regB); B2 = C3.certify(C, B['z'], r_d, r_c, rho_min=up(1.5*m)); setmode(0)
            if not B2['ok']: return False, f"containment at r* ({B2['why']})"
            Dz = IV(A['z']) - IV(B2['z']) + I*(IV(A['zd']) - IV(B2['zd'])) + I*I*(IV(A['z2']) - IV(B2['z2']))
            m = up(Dz.mag() + A['Krad'])
            if not np.all(m < B2['rho']): return False, "containment at r* (2)"
            dy = dy_hull(C, B2, kind, k)
            if not ((dy.lo > 0) if sgn > 0 else (dy.hi < 0)): return False, "phi_B2 not monotone"
            B = B2
        if s.prev is not None and not (glue_ok(s.prev, A, r_d) or glue_ok(A, s.prev, r_d)): return False, "glue left"
        s.record(A, r_d, r_c, kind=f"kinkA{kind}{k}"); s.record(B, r_d, r_c, kind=f"kinkB{kind}{k}")
        s.prev = B; s.z = B['zh']; s.ncross += 1
        return True, ""
    def save(s, partial=False):
        summ = dict(p=s.p_str, N=s.N, c=s.c, Theta=s.Theta, partial=partial, n_intervals=len(s.log), n_rejected=s.nfail,
                    n_kinks=s.ncross, covered_theta=[0.0, s.log[-1]['theta_hi']] if s.log else None,
                    max_dg_upper=max(L['dg'][1] for L in s.log) if s.log else None, seconds=time.time()-s.t0, intervals=s.log)
        with open(f"cert_p{s.p_str}_N{s.N}_T{s.Theta:g}_c{s.c:g}.json", "w") as f: json.dump(summ, f, indent=1)
        return summ
    def run(s, w0=None):
        r = 0.0; w = w0 or 0.004*s.p; r_end = s.Theta*s.p
        while r < r_end:
            r, w, cr = s.normal_to(r, r_end, w)
            if cr is None: break
            rstar, chg = cr
            done = False
            for delta in [1e-5*s.p, 1e-6*s.p, 1e-4*s.p, 1e-7*s.p]:
                if rstar - delta <= r: continue
                # certify normally up to r_d
                rr, ww, cr2 = s.normal_to(r, rstar - delta, min(w, rstar - delta - r))
                if cr2 is not None: raise RuntimeError(f"unexpected kink before r_d at theta={rr/s.p}")
                ok, why = s.cross(rstar, chg, delta)
                if ok: r = rstar + delta; done = True; break
                print("   crossing attempt failed:", why, flush=True)
                r = rr
            if not done: raise RuntimeError(f"could not cross kink at theta={rstar/s.p}: {chg}")
            w = max(1e-4*s.p, w)
        summ = dict(p=s.p_str, N=s.N, c=s.c, Theta=s.Theta, r_end=r_end, n_intervals=len(s.log), n_rejected=s.nfail,
                    n_kinks=s.ncross, max_dg_upper=max(L['dg'][1] for L in s.log), g_at_0=s.log[0]['g'],
                    g_at_end=s.log[-1]['g'], seconds=time.time()-s.t0, intervals=s.log)
        with open(f"cert_p{s.p_str}_N{s.N}_T{s.Theta:g}_c{s.c:g}.json", "w") as f: json.dump(summ, f, indent=1)
        print("DONE", {k: v for k, v in summ.items() if k != 'intervals'}, flush=True)
        return summ

if __name__ == "__main__":
    a = sys.argv
    Runner(a[1], int(a[2]), float(a[3]), float(a[4]) if len(a) > 4 else 1.0).run()
