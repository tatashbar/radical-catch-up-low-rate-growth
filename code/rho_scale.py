"""Scale of the shooting residual rho(D) (Table 5, last two columns).
Reads the stored shooting-map outputs project/code/shooting_*.txt (columns: D, rho, A(D), eta0, x, solve residual).
Reports, for each run: min rho / max solve residual, and min of rho/(r|F_1|), where
r F_1 = r V_0 - r D = A(D) + pi_{-inf} - theta p D  (A = r V_0 - pi_{-inf}; pi_{-inf} from lf_solve.profits).
Run from this directory: python3 rho_scale.py > rho_scale.out
"""
import glob, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "project", "code"))
from lf_solve import profits
pl, pf = profits(1.21, 4.0, 300)
pinf = float(pf[-1])
print(f"pi_(-inf) (gap 300) = {pinf:.3e}")
for f in sorted(glob.glob(os.path.join(HERE, "project", "code", "shooting_*.txt"))):
    head = open(f).readline()
    p = float(re.search(r"p=([0-9.e-]+)", head).group(1)); th = float(re.search(r"theta=([0-9.]+)", head).group(1))
    X = np.array([[float(v) for v in l.split()] for l in open(f) if not l.startswith("#") and len(l.split()) == 6])  # skips "solve failed" rows
    D, rho, A, res = X[:, 0], X[:, 1], X[:, 2], X[:, 5]
    keep = D < D[0]                     # drop the MPE itself (rho = 0 there)
    D, rho, A, res = D[keep], rho[keep], A[keep], res[keep]
    rF1 = np.abs(A + pinf - th * p * D)
    print(f"{os.path.basename(f)}: theta={th:g} p={p:g} points={len(D)} D in [{D.min():.3g},{D.max():.4g}] "
          f"min rho={rho.min():.3g}, max solve residual={res.max():.1e}, min rho/max residual={rho.min()/res.max():.2e}, "
          f"min rho/(r|F1|)={np.min(rho/rF1):.3g} (at D={D[np.argmin(rho/rF1)]:.3g})")
