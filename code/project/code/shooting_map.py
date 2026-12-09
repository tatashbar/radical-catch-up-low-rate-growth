# One-parameter shooting map for the tie loss d1. For each D we solve every MPE equation except the
# follower's equation at gap 1, with the constraint V0 - F1 = D in its place, and record rho(D) = that dropped residual.
# Every MPE with d1 = D is a zero of rho on the branch we follow. Continuation runs from the known MPE down to small D.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys
from newton_search import Model
class Shoot(Model):
    def rfull(s, v, D):
        R = s.resid(v); rho = R[s.N + 1]; R = R.copy(); R[s.N + 1] = v[0] - v[s.N + 1] - D; return R, rho
    def jfull(s, v):
        J = s.jac(v).tolil(); i = s.N + 1; J.rows[i] = [0, i]; J.data[i] = [1.0, -1.0]; return J.tocsc()
    def solve(s, v, D, it=60, tol=2e-8):
        R, rho = s.rfull(v, D); nr = np.linalg.norm(R, np.inf)
        for k in range(it):
            if nr < tol: return v, rho, nr
            dv = spl.spsolve(s.jfull(v), -R); t = 1.0
            while t > 1e-7:
                v2 = v + t*dv; R2, rho2 = s.rfull(v2, D); n2 = np.linalg.norm(R2, np.inf)
                if np.isfinite(n2) and n2 < (1 - 1e-4*t)*nr: break
                t /= 2
            v, R, rho, nr = v2, R2, rho2, n2
        return v, rho, nr
if __name__ == '__main__':
    out = open(sys.argv[2], 'w') if len(sys.argv) > 2 else sys.stdout
    d = np.load(sys.argv[1]); p = float(d['p']); r = float(d['r']); N = len(d['L']) - 1; m = Shoot(r, p, N)
    pmin = m.pf.min(); v = np.r_[d['L'][0], d['L'][1:], d['F'][1:]]; D0 = d['F'][0] - d['F'][1]
    A0 = r*d['L'][0] - pmin
    print(f'# {sys.argv[1]}  p={p:g} theta={r/p:g}  MPE d1={D0:.4f} A={A0:.5f}  2.2/A={2.2/A0:.2f}', file=out, flush=True)
    print('#   D        rho(D)       A(D)    eta0   x=ell1  solve-residual', file=out, flush=True)
    Ds = np.geomspace(D0, 0.05, int(sys.argv[3]) if len(sys.argv) > 3 else 160)
    fails = 0
    for D in Ds:
        v2, rho, nr = m.solve(v, D)
        if nr > 1e-7:
            fails += 1; print(f'{D:9.4f}  solve failed (residual {nr:.1e})', file=out, flush=True)
            if fails > 3: break
            continue
            continue
        v = v2; V0, L, F = m.unpack(v); x = L[1] - L[0]
        print(f'{D:9.4f}  {rho: .4e}  {r*V0 - pmin: .5f}  {np.clip(x,0,2):.3f}  {x: .4f}  {nr:.0e}', file=out, flush=True)
