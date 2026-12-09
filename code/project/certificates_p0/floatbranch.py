# Float branch at p = 0 (predictor only; no claims): policy iteration at r = 0.1 on gaps 0..M, then Newton continuation
# in r on the M-chain.  Returns finite blocks z (t3core layout, N-block) at requested r values.
import sys, os, numpy as np, fastinf as FI, cert_inf as CI
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
HERE = os.path.dirname(os.path.abspath(__file__))

def start(M=600, r0=0.1):
    f = os.path.join(HERE, f"_start_M{M}_r{r0:g}.npy")
    if os.path.exists(f): return np.load(f)
    import lf_solve as LS
    R = LS.solve(r0, 0.0, c=1.0, eb=2.0, quad=True, iters=6000, damp=0.2, N=M)
    V0 = R['L'][0]; v = np.concatenate([[r0*V0], R['L'][1:]-V0, R['F'][1:]-V0])
    FM = FI.Fast(M, 0.0); v, nf = FM.newton(v, r0, maxit=100); assert nf < 1e-10, nf
    np.save(f, v); return v

def continue_to(FM, v, r_from, r, fac=0.87):
    rr = r_from
    while rr != r:
        tgt = r if abs(r - rr) <= (1-fac)*rr else (rr*fac if r < rr else rr/fac)
        vn, nf = FM.newton(v.copy(), tgt, maxit=100)
        if nf > 1e-9:
            fac = 1 - (1-fac)/2
            if fac > 0.99999: raise RuntimeError(f"continuation failed at r={tgt}")
            continue
        v, rr = vn, tgt; fac = min(0.87, 1 - (1-fac)*1.5)
    return v

def branch_z(rs, N=200, M=600, r0=0.1):
    FM = FI.Fast(M, 0.0); v = start(M, r0); out = {}; rp = r0
    for r in sorted(rs, reverse=True) if min(rs) < r0 else sorted(rs):
        v = continue_to(FM, v, rp, r); rp = r
        mu = CI.mass_banded(FM, v); z, tail = FI.to_z(v, mu, N, M); out[r] = z
    return out
