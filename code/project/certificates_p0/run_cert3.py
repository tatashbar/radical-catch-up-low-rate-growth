# Resumable driver.  Same certificate as run_cert2.py (cert3.certify, glue, kink crossing),
# plus: checkpoint/resume after every certified interval, a log file regenerated from the checkpoint (so the
# log and the JSON always list the same intervals), a fix for an empty kink list, and a wall-clock budget.
# usage: OPENBLAS_NUM_THREADS=1 python3 run_cert3.py p_str N Theta budget_seconds [tag]
import sys, os, json, time, pickle, numpy as np
import cert3 as C3, run_cert2 as RC

SLIM = ('z', 'zd', 'z2', 'zl', 'zh', 'h', 'rm', 'rho', 'Krad', 'dg', 'g')

class Runner3(RC.Runner):
    def __init__(s, p_str, N, Theta, budget, tag=""):
        s.budget = budget; s.tag = tag
        s.base = f"cert_p{p_str}_N{N}_T{Theta:g}{tag}"
        s.ckpt = s.base + ".ckpt"
        if os.path.exists(s.ckpt):
            import cert as CE
            s.p = float(p_str); s.C = CE.Consts(p_str, N); s.N = N; s.Theta = Theta; s.c = 1.0; s.p_str = p_str
            with open(s.ckpt, "rb") as f: st = pickle.load(f)
            s.log, s.prev, s.z, s.r, s.w = st['log'], st['prev'], st['z'], st['r'], st['w']
            s.nfail, s.ncross, s.elapsed0, s.nchunks = st['nfail'], st['ncross'], st['elapsed'], st['nchunks'] + 1
        else:
            super().__init__(p_str, N, Theta, 1.0)
            s.r = 0.0; s.w = 0.004*s.p; s.elapsed0 = 0.0; s.nchunks = 1
        s.t0 = time.time() - s.elapsed0; s.tstart = time.time()
        s.write_log()
    def line(s, L):
        return (f"[{L['t']:9.1f}s] {L['kind']:9s} theta [{L['theta_lo']:.9f},{L['theta_hi']:.9f}] "
                f"g in [{L['g'][0]:.9f},{L['g'][1]:.9f}] dg/dr in [{L['dg'][0]:.6g},{L['dg'][1]:.6g}]")
    def write_log(s):
        with open(s.base + ".log", "w") as f:
            f.write(f"# p={s.p_str} N={s.N} Theta={s.Theta:g} c=1 eta_bar=2 kappa=0.01 lambda=1.21 sigma=4\n")
            for L in s.log: f.write(s.line(L) + "\n")
    def record(s, res, r, r_hi, kind="normal"):
        L = dict(r_lo=r, r_hi=r_hi, theta_lo=r/s.p, theta_hi=r_hi/s.p, dg=res['dg'], g=res['g'], kind=kind,
                 t=time.time()-s.t0)
        s.log.append(L)
        with open(s.base + ".log", "a") as f: f.write(s.line(L) + "\n")
        print(s.line(L), flush=True)
    def checkpoint(s):
        st = dict(log=s.log, prev={k: s.prev[k] for k in SLIM} if s.prev is not None else None, z=s.z, r=s.r, w=s.w,
                  nfail=s.nfail, ncross=s.ncross, elapsed=time.time()-s.t0, nchunks=s.nchunks)
        with open(s.ckpt + ".tmp", "wb") as f: pickle.dump(st, f)
        os.replace(s.ckpt + ".tmp", s.ckpt)
    def out_of_time(s): return time.time() - s.tstart > s.budget
    def normal_to(s, r, r_target, w):
        C = s.C
        while r < r_target:
            r_hi = min(r + w, r_target)
            res = C3.certify(C, s.z, r, r_hi, zl_given=(s.prev['zh'] if s.prev is not None else None))
            ok = res['ok']
            if ok and s.prev is not None:
                ok = RC.glue_ok(s.prev, res, r) or RC.glue_ok(res, s.prev, r)
                if not ok: res['why'] = 'glue'
            if not ok:
                s.nfail += 1
                cr = s.find_crossing(r, r_hi)
                if cr is not None: return r, w, cr
                w = 0.5*(r_hi - r)
                if w < 1e-7*s.p: raise RuntimeError(f"stuck at theta={r/s.p}: {res['why']}")
                continue
            s.record(res, r, r_hi); s.prev = res; s.z = res['zh']; r = r_hi; w = 1.4*(r_hi - s.log[-1]['r_lo'])
            s.r, s.w = r, w; s.checkpoint()
            if s.out_of_time(): raise TimeoutError
        return r, w, None
    def find_crossing(s, r0, r1):
        cr = super().find_crossing(r0, r1)
        if cr is None: return None
        first, grp = cr
        if not np.isfinite(first) or len(grp) == 0: return None
        return cr
    def cross(s, rstar, chg, delta):
        ok, why = super().cross(rstar, chg, delta)
        if ok:
            s.r = rstar + delta; s.w = max(1e-4*s.p, s.w); s.checkpoint()
        return ok, why
    def run3(s):
        r_end = s.Theta*s.p
        try:
            r, w = s.r, s.w
            while r < r_end:
                r, w, cr = s.normal_to(r, r_end, w)
                if cr is None: break
                rstar, chg = cr
                done = False
                for delta in [1e-5*s.p, 1e-6*s.p, 1e-4*s.p, 1e-7*s.p]:
                    if rstar - delta <= r: continue
                    rr, ww, cr2 = s.normal_to(r, rstar - delta, min(w, rstar - delta - r))
                    if cr2 is not None: raise RuntimeError(f"unexpected kink before r_d at theta={rr/s.p}")
                    r = rr
                    ok, why = s.cross(rstar, chg, delta)
                    if ok: r = rstar + delta; done = True; break
                    print("   crossing attempt failed:", why, flush=True)
                if not done: raise RuntimeError(f"could not cross kink at theta={rstar/s.p}: {chg}")
                w = max(1e-4*s.p, w); s.r, s.w = r, w; s.checkpoint()
                if s.out_of_time(): raise TimeoutError
        except TimeoutError:
            print(f"# chunk {s.nchunks} stopped at theta={s.r/s.p:.6f} (budget); resume by rerunning", flush=True)
            return None
        s.r = r; s.checkpoint()
        lg = s.log
        summ = dict(p=s.p_str, N=s.N, c=1.0, eta_bar=2.0, kappa="0.01", lam="1.21", sigma=4.0, Theta=s.Theta,
                    r_end=r_end, complete=True, n_intervals=len(lg),
                    n_normal=sum(L['kind'] == 'normal' for L in lg), n_kink_pieces=sum(L['kind'] != 'normal' for L in lg),
                    n_kinks=s.ncross, n_rejected=s.nfail, max_dg_upper=max(L['dg'][1] for L in lg),
                    min_dg_lower=min(L['dg'][0] for L in lg),
                    covered_theta=[lg[0]['theta_lo'], lg[-1]['theta_hi']], g_at_0=lg[0]['g'], g_at_end=lg[-1]['g'],
                    seconds=time.time()-s.t0, chunks=s.nchunks, intervals=lg)
        with open(s.base + ".json", "w") as f: json.dump(summ, f, indent=1)
        s.write_log()
        with open(s.base + ".log", "a") as f:
            f.write("DONE " + json.dumps({k: v for k, v in summ.items() if k != 'intervals'}) + "\n")
        print("DONE", {k: v for k, v in summ.items() if k != 'intervals'}, flush=True)
        return summ

if __name__ == "__main__":
    a = sys.argv
    R = Runner3(a[1], int(a[2]), float(a[3]), float(a[4]), a[5] if len(a) > 5 else "")
    if os.path.exists(R.base + ".json"): print("already complete:", R.base + ".json"); sys.exit(0)
    R.run3()
