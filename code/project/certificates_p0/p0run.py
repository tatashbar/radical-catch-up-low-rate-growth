# Resumable driver at p = 0, parametrised by r directly (p = 0, no theta = r/p).  Certifies consecutive r-intervals
# covering [r_a, r_b] (increasing r); consecutive intervals are glued (the neighbour's zero at the common point lies in
# this interval's uniqueness box, finite block AND tail ball), so the certified zeros form one continuous branch.
# Kinks of BR are not crossed with forced pieces: the slope enclosures use the hull of difference quotients
# ([0,1/c]) where a component straddles a kink, which is valid for the Krawczyk test (no derivative test needed).
# usage: OPENBLAS_NUM_THREADS=1 python3 p0run.py r_a r_b budget_seconds [w0_rel]
import sys, os, json, time, pickle, numpy as np
import cert as CE, cert_inf as CI, cert_p0 as CP, run_cert2 as RC, run_inf as RI

SLIM = ('z', 'zd', 'z2', 'zl', 'zh', 'h', 'rm', 'rho', 'Krad', 'g', 'xt', 'yt', 'tailR', 'tailRout')
N = 200

def glue(A, B, r):
    return (RC.glue_ok(A, B, r) and RI.tail_in_ball(A, B, r)) or (RC.glue_ok(B, A, r) and RI.tail_in_ball(B, A, r))

def RC_cross_checks(s, C, A, B, kind, k, regA, regB, r_d, r_c, setmode):
    """checks of run_cert2.Runner.cross, then records the kink pair.  Returns '' on success, else the reason."""
    from iv import IV, dn, up
    if not (A['ok'] and B['ok']): return f"overlap certify A:{A['why']} B:{B['why']}"
    if not (A['Ws'] and B['Ws']): return f"derivative contraction A:{A['dgwhy']} B:{B['dgwhy']}"
    thr = C.ceb if 2 in (regA, regB) else 0.0
    sgn = 1.0 if (regA, regB) in ((1, 2), (3, 1), (3, 2)) else -1.0
    for R_ in (A, B):
        dy = RC.dy_hull(C, R_, kind, k)
        if not ((dy.lo > 0) if sgn > 0 else (dy.hi < 0)): return f"phi not monotone {dy}"
    a = RC.ycomp(C, kind, k)
    def phiA(dl):
        d = IV(dl); cz = IV(A['z']) + d*IV(A['zd']) + d*d*IV(A['z2'])
        return RC.ival_dot(a, IV(dn(cz.lo - A['Krad']), up(cz.hi + A['Krad']))) - thr
    f0 = float(RC.ival_dot(a, IV(A['z'])).mid() - thr); f1 = float(RC.ival_dot(a, IV(A['zd'])).mid())
    dc = -f0/f1; eps = max(1e-12*A['h'], 1e-30); found = False
    for _ in range(40):
        lo_, hi_ = phiA(dc - eps), phiA(dc + eps)
        good = (lo_.hi < 0 and hi_.lo > 0) if sgn > 0 else (lo_.lo > 0 and hi_.hi < 0)
        if good and abs(dc) + eps <= A['h']: found = True; break
        eps *= 3.0
    if not found: return "root of phi_A not localised"
    I = IV(dn(dc - eps), up(dc + eps))
    def contained(Bx):
        Dz = IV(A['z']) - IV(Bx['z']) + I*(IV(A['zd']) - IV(Bx['zd'])) + I*I*(IV(A['z2']) - IV(Bx['z2']))
        m = up(Dz.mag() + A['Krad']); return bool(np.all(m < Bx['rho'])), m
    okc, m = contained(B)
    if not okc:
        setmode(regB); B2 = CP.certify_p0(C, B['z'], r_d, r_c, deriv=True, rho_min=up(1.5*m)); setmode(0)
        if not (B2['ok'] and B2['Ws']): return f"containment at r* ({B2['why']} {B2.get('dgwhy')})"
        okc, m = contained(B2)
        if not okc: return "containment at r* (2)"
        dy = RC.dy_hull(C, B2, kind, k)
        if not ((dy.lo > 0) if sgn > 0 else (dy.hi < 0)): return "phi_B2 not monotone"
        B = B2
    if not RI.tail_in_ball(B, A): return "tail of A not in B's tail ball"
    if s.prev is not None and not glue(s.prev, A, r_d): return "glue left"
    s.add(A, r_d, r_c, kind=f"kinkA{kind}{k}"); s.add(B, r_d, r_c, kind=f"kinkB{kind}{k}")
    s.r = r_c; s.w = max(s.w, 1e-4*r_c); s.checkpoint()
    return ""

class Run:
    def __init__(s, ra, rb, budget, w0rel=1e-3):
        s.ra, s.rb, s.budget = ra, rb, budget
        s.base = f"cert_p0_N{N}_r{ra:g}_{rb:g}"; s.ckpt = s.base + ".ckpt"
        s.C = CE.Consts("0", N); s.C.Mf = CI.InfMf(N, 0.0)
        if os.path.exists(s.ckpt):
            st = pickle.load(open(s.ckpt, "rb"))
            s.log, s.prev, s.z, s.r, s.w, s.nfail, s.el0, s.nch = (st[k] for k in ('log', 'prev', 'z', 'r', 'w', 'nfail', 'elapsed', 'nchunks'))
            s.nch += 1; s.w = max(s.w, 1e-4*s.r)
        else:
            import floatbranch as FB
            z = FB.branch_z([ra], N=N)[ra]
            s.z, nf = s.C.Mf.newton(z, ra); assert nf < 1e-10, nf
            s.log, s.prev, s.r, s.w, s.nfail, s.el0, s.nch = [], None, ra, w0rel*ra, 0, 0.0, 1
        s.t0 = time.time() - s.el0; s.tstart = time.time()
        if os.path.exists(s.ckpt): s.write_log()
    def line(s, L):
        dg = L['dg']; dgs = "n/a" if dg is None else f"[{dg[0]:.4g},{dg[1]:.4g}]"
        return (f"[{L['t']:8.1f}s] {L.get('kind','normal'):9s} r [{L['r_lo']!r},{L['r_hi']!r}] g in [{L['g'][0]:.10f},{L['g'][1]:.10f}] "
                f"dg {dgs} M={L['M']} T={L['tailT']:.3g} ratio={L['ratio']:.3f}")
    def checkpoint(s):
        st = dict(log=s.log, prev=s.prev, z=s.z, r=s.r, w=s.w, nfail=s.nfail, elapsed=time.time()-s.t0, nchunks=s.nch)
        pickle.dump(st, open(s.ckpt + ".tmp", "wb")); os.replace(s.ckpt + ".tmp", s.ckpt)
    def find_crossing(s, r0, r1):
        """first change of a (non-deep) regime of the float branch on [r0, r1]; bisection for its location."""
        Mf = s.C.Mf
        z0 = s.z
        for f in (1.0, 0.2, 0.04, 0.008, 0.0016):
            r1 = r0 + f*(r1 - r0) if f < 1 else r1
            z1, nf = Mf.newton(z0.copy(), r1)
            if nf <= 1e-9: break
            print(f"   (find_crossing: newton failed at r1={r1:.10g}, nf={nf:.1e})", flush=True)
        else:
            return None
        R0 = RI.regimes_deep(s.C, z0); R1 = RI.regimes_deep(s.C, z1)
        chg = [('L', k, R0[0][k], R1[0][k]) for k in np.nonzero(R0[0] != R1[0])[0]] + \
              [('F', k, R0[1][k], R1[1][k]) for k in np.nonzero(R0[1] != R1[1])[0]]
        print(f"   regime changes on [{r0:.8g},{r1:.8g}]: {chg}", flush=True)
        if not chg: return None
        def yk(z, kind, k):
            yL, G, eta, e = Mf.policies(z); return yL[k] if kind == 'L' else G[k+1]
        roots = []
        for (kind, k, ra, rb) in chg:
            thr = s.C.ceb if 2 in (ra, rb) else 0.0
            a, b, za = r0, r1, z0; fa = yk(z0, kind, k) - thr
            for _ in range(80):
                m = 0.5*(a + b); zm, _ = Mf.newton(za.copy(), m)
                fm = yk(zm, kind, k) - thr
                if np.sign(fm) == np.sign(fa): a, za, fa = m, zm, fm
                else: b = m
                if b - a < 1e-14*b: break
            roots.append((0.5*(a + b), (kind, k, ra, rb)))
        roots.sort(); first = roots[0][0]
        grp = [c for (rt, c) in roots if rt - first < 1e-9*first]
        print(f"   first kink at r*={first!r}: {grp}", flush=True)
        return first, grp
    def try_cross(s, rstar, grp):
        """forced pieces A (left regime) and B (right regime) on [r*-d, r*+d]; as run_cert2.Runner.cross, with
        certify_p0 (derivative contraction needed for the monotonicity of phi; the sign of dg/dr is not needed)."""
        if len(grp) != 1: print("   simultaneous kinks", grp); return False
        kind, k, regA, regB = grp[0]; C = s.C; Mf = C.Mf
        def setmode(v):
            if kind == 'L': Mf.modeL[k] = v
            else: Mf.modeF[k+1] = v
        for dl in (1e-6, 1e-7, 1e-5, 1e-8):
            delta = dl*rstar; r_d, r_c = max(rstar - delta, s.r), rstar + delta
            if r_c >= s.rb: continue
            saved = (s.r, s.w, s.z, s.prev, len(s.log))
            # certify up to r_d (natural system)
            okL = s.advance_to(r_d)
            if not okL: s.restore(saved); continue
            setmode(regA); A = CP.certify_p0(C, s.z, r_d, r_c, deriv=True)
            setmode(regB); B = CP.certify_p0(C, A.get('zh', s.z), r_d, r_c, deriv=True); setmode(0)
            why = RC_cross_checks(s, C, A, B, kind, k, regA, regB, r_d, r_c, setmode)
            if why:
                print(f"   crossing attempt (delta={dl:g} r*) failed: {why}", flush=True); s.restore(saved); continue
            return True
        return False
    def restore(s, saved):
        s.r, s.w, s.z, s.prev, n = saved; del s.log[n:]
        s.checkpoint(); s.write_log()
    def write_log(s):
        """regenerate the log from the checkpointed interval list (the log is a readable mirror of the JSON)."""
        with open(s.base + ".log", "w") as f:
            for L in s.log: f.write(s.line(L) + "\n")
    def advance_to(s, r_t):
        """natural-system intervals up to r_t (no crossings); False if it fails."""
        w = min(s.w, r_t - s.r)
        while s.r < r_t:
            r_hi = min(s.r + w, r_t)
            res = CP.certify_p0(s.C, s.z, s.r, r_hi)
            ok = res['ok'] and (s.prev is None or glue(s.prev, res, s.r))
            if not ok:
                w = 0.5*(r_hi - s.r)
                if w < 1e-9*s.r: return False
                continue
            s.add(res, s.r, r_hi); w = 1.4*(r_hi - s.r); s.r = r_hi; s.w = w
        return True
    def add(s, res, r_lo, r_hi, kind="normal"):
        L = dict(r_lo=r_lo, r_hi=r_hi, g=res['g'], dg=res['dg'], dgwhy=res['dgwhy'], M=res['M'], tailT=res['tailT'],
                 tailR=res['tailR'], ratio=res['ratio'], t=time.time()-s.t0, kind=kind)
        if not s.log:
            pickle.dump({k: res[k] for k in SLIM}, open(s.base + ".first", "wb"))
        s.log.append(L); print(s.line(L), flush=True)
        with open(s.base + ".log", "a") as f: f.write(s.line(L) + "\n")
        s.prev = {k: res[k] for k in SLIM}; s.z = res['zh']
        s.checkpoint()
    def run(s, deriv_every=0):
        while s.r < s.rb:
            if time.time() - s.tstart > s.budget:
                print(f"# chunk {s.nch} stopped at r={s.r!r} after {len(s.log)} intervals (budget); rerun to resume", flush=True)
                return False
            r_hi = min(s.r + s.w, s.rb)
            if s.rb - r_hi < 0.05*s.w: r_hi = s.rb
            dv = bool(deriv_every) and (len(s.log) % deriv_every == 0)
            res = CP.certify_p0(s.C, s.z, s.r, r_hi, deriv=dv)
            ok = res['ok']
            if ok and s.prev is not None and not glue(s.prev, res, s.r): ok = False; res['why'] = 'glue'
            if not ok:
                s.nfail += 1; s.w = 0.5*(r_hi - s.r)
                print(f"   reject [{s.r:.8g},{r_hi:.8g}]: {res['why']}", flush=True)
                if s.w < 2e-4*s.r:
                    cr = s.find_crossing(s.r, min(s.r + 0.05*s.r, s.rb))
                    if cr is not None and s.try_cross(*cr): continue
                if s.w < 1e-8*s.r: raise RuntimeError(f"stuck at r={s.r}: {res['why']}")
                continue
            s.w = 1.4*(r_hi - s.r); r0 = s.r; s.r = r_hi; s.add(res, r0, r_hi)
        lg = s.log
        summ = dict(p="0", N=N, c=1.0, eta_bar=2.0, kappa="0.01", lam="1.21", sigma=4.0, r_a=s.ra, r_b=s.rb, complete=True,
                    n_intervals=len(lg), n_rejected=s.nfail, max_g_upper=max(L['g'][1] for L in lg),
                    min_g_lower=min(L['g'][0] for L in lg), g_first=lg[0]['g'], g_last=lg[-1]['g'],
                    max_tailT=max(L['tailT'] for L in lg), seconds=time.time()-s.t0, chunks=s.nch, intervals=lg)
        json.dump(summ, open(s.base + ".json", "w"), indent=1); s.write_log()
        print("DONE", {k: v for k, v in summ.items() if k != 'intervals'}, flush=True)
        return True

if __name__ == "__main__":
    a = sys.argv
    R = Run(float(a[1]), float(a[2]), float(a[3]), float(a[4]) if len(a) > 4 else 1e-3)
    if os.path.exists(R.base + ".json"): print("already complete:", R.base + ".json"); sys.exit(0)
    R.run(deriv_every=int(a[5]) if len(a) > 5 else 0)
