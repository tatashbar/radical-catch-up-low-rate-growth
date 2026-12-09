# Resumable driver for the INFINITE-chain certificate: run_cert3.Runner3 with the finite model replaced by
# cert_inf.InfMf (long-chain predictor) and cert3.certify replaced by cert_inf.certify_inf (tail lemma + coupling).
# Gluing of neighbouring intervals (and the kink-crossing containment) also checks the tail: the neighbour's tail
# solution must lie in this interval's tail uniqueness ball, so the glued solutions agree on the whole chain.
# usage: OPENBLAS_NUM_THREADS=1 python3 run_inf.py p_str N Theta budget_seconds _inf
import sys, os, time, numpy as np
import cert3 as C3, cert_inf as CI, run_cert3 as R3, run_cert2 as RC
from iv import up, u
C3.certify = CI.certify_inf          # used by Runner3.normal_to and run_cert2.Runner.cross
R3.SLIM = R3.SLIM + ('xt', 'yt', 'tailR', 'tailRout')

_regimes = RC.regimes
def regimes_deep(C, z, kdeep=20):
    # In the infinite chain the leader effort eta_s switches off gap by gap deep in the chain (eta ~ 1e-12 there).
    # These zero-kinks of BR are not crossed with forced pieces: the certificate treats them with the hull of
    # difference quotients of BR (slope interval [0,1/c]), valid for the Krawczyk and the derivative test alike.
    RL, RF = _regimes(C, z)
    RL = RL.copy(); RL[kdeep:][RL[kdeep:] == 3] = 1
    return RL, RF
RC.regimes = regimes_deep

from iv import IV

def _pad(a, L): return np.concatenate([a, np.full(L - a.size, a[-1])]) if a.size < L else a

def _sn(D):
    """rigorous (sup|w_s|, sup|w_s - w_{s-1}|), w_N = 0, for an IV array D enclosing w_{N+1..}."""
    Dp = IV(np.concatenate([[0.0], D.lo]), np.concatenate([[0.0], D.hi]))
    inc = Dp[slice(1, None)] - Dp[slice(0, -1)]
    return float(np.max(D.mag())), float(np.max(inc.mag()))

def tail_dist(A, B, r=None):
    """rigorous seminorm bounds (U,Du,V,Dv) of tauhat_A - tauhat_B (exact quadratics in r, constant beyond M):
    at the point r (r given), or for all r of the common interval of A and B (r None; A and B on the same interval)."""
    out = []
    for key in ('xt', 'yt'):
        a, b = A[key], B[key]
        L = max(np.asarray(a[0]).size, np.asarray(b[0]).size)
        a = [IV(_pad(np.asarray(t, float), L)) for t in a]; b = [IV(_pad(np.asarray(t, float), L)) for t in b]
        if r is None:
            assert A['rm'] == B['rm'] and A['h'] == B['h']
            D = IV(-A['h'], A['h'])
            d = [a[i] - b[i] for i in range(3)]
            w = d[0] + D*d[1] + D*D*d[2]
        else:
            DA = IV(r) - IV(A['rm']); DB = IV(r) - IV(B['rm'])
            w = (a[0] + DA*a[1] + DA*DA*a[2]) - (b[0] + DB*b[1] + DB*DB*b[2])
        out += list(_sn(w))
    return np.array(out)

def tail_in_ball(A, B, r=None):
    """B's tail solution lies in A's tail uniqueness ball."""
    d = tail_dist(A, B, r)
    return bool(np.all(up(d + np.asarray(B['tailR'])) <= np.asarray(A['tailRout'])))

_glue_ok = RC.glue_ok
def glue_ok_inf(A, B, r):
    return _glue_ok(A, B, r) and tail_in_ball(A, B, r)
RC.glue_ok = glue_ok_inf

class RunnerInf(R3.Runner3):
    def __init__(s, p_str, N, Theta, budget, tag="_inf", theta0=0.0):
        super().__init__(p_str, N, Theta, budget, tag)
        s.C.Mf = CI.InfMf(N, float(p_str))
        if not os.path.exists(s.ckpt):           # fresh start: move the start point onto the infinite chain
            if theta0 > 0:                       # segment run: float continuation of the finite branch to theta0
                import contin as CO, t3core as T
                zf = CO.branch(T.Model(N=N, p=float(p_str)), [theta0])[theta0]
                s.r = theta0*s.p
                s.z, nf = s.C.Mf.newton(zf, s.r)
            else:
                s.z, nf = s.C.Mf.newton(s.z, 0.0)
    def line(s, L):
        return super().line(L) + f" M={L.get('M')} tailT={L.get('tailT', float('nan')):.3g}"
    def record(s, res, r, r_hi, kind="normal"):
        L = dict(r_lo=r, r_hi=r_hi, theta_lo=r/s.p, theta_hi=r_hi/s.p, dg=res['dg'], g=res['g'], kind=kind,
                 t=time.time()-s.t0, M=res.get('M'), tailT=res.get('tailT'), tailR=res.get('tailR'),
                 tailRout=res.get('tailRout'))
        if not s.log:                            # keep the first interval (segment junction check)
            import pickle
            with open(s.base + ".first", "wb") as f: pickle.dump({k: res[k] for k in R3.SLIM}, f)
        s.log.append(L)
        with open(s.base + ".log", "a") as f: f.write(s.line(L) + "\n")
        print(s.line(L), flush=True)
    def cross(s, rstar, chg, delta):
        saved = (s.prev, s.z, s.ncross, s.r, s.w)
        buf = []; calls = []; orig = C3.certify
        s.record = lambda res, r, r_hi, kind="normal": buf.append((res, r, r_hi, kind))
        def cert_wrap(*a, **k):
            res = orig(*a, **k); calls.append(res); return res
        C3.certify = cert_wrap
        try:
            ok, why = RC.Runner.cross(s, rstar, chg, delta)
        finally:
            del s.record; C3.certify = orig
        if ok:
            A, B = buf[0][0], buf[1][0]
            if not tail_in_ball(B, A):           # z_A(r*) in B's box was checked by cross(); now the tail of A
                s.prev, s.z, s.ncross, s.r, s.w = saved
                return False, "tail of A not in B's tail ball"
            for (res, r, r_hi, kind) in buf: s.record(res, r, r_hi, kind)
            s.r = rstar + delta; s.w = max(1e-4*s.p, s.w); s.checkpoint()
        return ok, why

if __name__ == "__main__":
    a = sys.argv
    R = RunnerInf(a[1], int(a[2]), float(a[3]), float(a[4]), a[5] if len(a) > 5 else "_inf",
                  float(a[6]) if len(a) > 6 else 0.0)
    if os.path.exists(R.base + ".json"): print("already complete:", R.base + ".json"); sys.exit(0)
    R.run3()
