"""Numbers quoted in the text of the paper that no other program prints.
Each block names the place in the paper.  Reads the stored equilibria, the stored shooting-map
outputs and the stored certificate files; solves the limit problem with project/limit/limit.py and one
example with project/code/lf_solve.py.
Run from this directory: python extra_numbers.py > extra_numbers.out
"""
import glob, json, os, sys
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
PC = os.path.join(HERE, "project", "code")
sys.path.insert(0, PC); sys.path.insert(0, os.path.join(HERE, "project", "limit"))
os.chdir(PC)
from lf_solve import profits, solve
from limit import model
from occupation import chain
lnl = np.log(1.21)

print("1. Example after Theorem 1: lambda = 4, sigma = 4, kappa = 1, p = 0.5, r = 0.001, c = 1, cap 2 (quadratic cost)")
def profits_small_root(lam, sig, N):
    # same profit equation as lf_solve.profits, with a root tolerance that stays accurate when lambda**(-s) is tiny
    pl = np.zeros(N+1); pf = np.zeros(N+1)
    for s in range(N+1):
        if s == 0: rho = 1.0
        else:
            f = lambda rho: rho**sig - lam**(-s)*(sig*rho**(sig-1)+1)/(sig+rho**(sig-1))
            # the ratio in f lies between 1/sig and 1, so the root lies between these two points
            rho = brentq(f, (lam**(-s)/sig)**(1/sig)*(1 - 1e-12), min(1.0, lam**(-s/sig)*(1 + 1e-12)), xtol=1e-300, rtol=1e-15, maxiter=500)
        x = rho**(1-sig); pl[s] = x/(sig+x); pf[s] = 1/(sig*x+1)
    return pl, pf
import lf_solve
lf_solve.profits = profits_small_root
for N in (150, 300):
    R = solve(0.001, 0.5, lam=4.0, sig=4.0, kap=1.0, eb=2.0, c=1.0, N=N, iters=20000, damp=0.3, quad=True)
    L = R['L']; ell = L[1:] - L[:-1]; eL = R['eL']; mu = R['mu']
    neg = np.nonzero(ell < 0)[0] + 1
    first = int(neg[0]) if neg.size else None
    zs = np.nonzero(eL[:N] < 1e-9)[0]      # the damped iteration leaves efforts of order 1e-10 where the best response is 0
    zero = int(zs[0]) if zs.size else N
    contig = bool(first is not None and np.all(ell[first-1:100] < 0))
    print(f"  N={N}: iterations {R['it']}, last change of efforts {R['d']:.1e}; first gap s with L_s - L_(s-1) < 0: {first} "
          f"(negative at every gap from there to 100: {contig}; smallest increment {ell.min():.4e}); smallest gap at which the leader's effort is below 1e-9: {zero}; "
          f"stationary mass at gaps above {zero}: {mu[zero+1:].sum():.1e}; g = {R['g']:.5f}")

lf_solve.profits = profits
print("\n2. Limit problem (Result 1), k = 0, c = 1: tie value A = theta v, growth rate, and theta * g_lim")
A_inf = (np.sqrt(65) - 7) / 4
print(f"  closed form of Proposition 3: (sqrt(65)-7)/4 = {A_inf:.6f}; times ln(lambda) = {lnl*A_inf:.6f}")
prev = None
for th in (1/16, 1/8, 1/4, 1/2, 1.0, 30.0, 100.0, 1e3, 1e4):
    # above theta = 30 the solver is started from the previous solution, rescaled (v like 1/theta, z* like 1/sqrt(theta+2))
    R = model(th, 0.0) if th <= 30 else model(th, 0.0, guess=(prev[1]*prev[0]/th, prev[2]*np.sqrt((prev[0]+2)/(th+2))))
    if R is None: print(f"  theta={th:g}: no solution found"); continue
    prev = (th, R['v'], R['xs'])
    print(f"  theta={th:<8g} A={R['rV0']:.5f}  z*={R['xs']:.5f}  plateau effort={R['e']:.6f}  atom={R['atom']:.5f}  "
          f"g_lim={R['g']:.6f}  theta*g_lim={th*R['g']:.5f}")
thA = brentq(lambda t: model(t, 0.0)['rV0'] - 0.20, 0.3, 1.0, xtol=1e-6)
print(f"  the tie value of the limit problem equals 0.20 at theta = {thA:.3f} and is larger above")

print("\n3. Limit against the 30 stored equilibria with p <= 5e-5, c = 1 (Section 5): without and with the correction")
rows = []
for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
    d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap'])
    if p <= 0 or p > 1e-4 or float(d['c']) != 1: continue
    eL, mu = d['eL'], d['mu']
    g = lnl*(2*eL[0]*mu[0] + np.sum(mu[1:]*eL[1:]))
    k, th = kap/np.sqrt(p), r/p
    R = model(th, k)
    rows.append((k, th, p, g, R['g'], R['g'] + lnl*kap*R['atom']))
rows.sort()
k0 = [x for x in rows if x[0] == 0]
print(f"  runs: {len(rows)}; with k = 0: {len(k0)}")
print(f"  k = 0: computed g / g_lim between {min(x[3]/x[4] for x in k0):.4f} and {max(x[3]/x[4] for x in k0):.4f}")
print(f"  all runs: computed g / g_lim between {min(x[3]/x[4] for x in rows):.4f} and {max(x[3]/x[4] for x in rows):.4f}")
w = max(rows, key=lambda x: x[3]/x[4])
print(f"  largest shortfall of the limit: k = {w[0]:.2f}, theta = {w[1]:g}, p = {w[2]:.1e}: g_lim = {w[4]:.5f}, computed {w[3]:.5f}, "
      f"shortfall {100*(1 - w[4]/w[3]):.1f}%")
print(f"  all runs: computed g / (g_lim + ln(lambda) kappa M) between {min(x[3]/x[5] for x in rows):.4f} and {max(x[3]/x[5] for x in rows):.4f}")

print("\n4. Routes to (H_A): discounted share of time at the tie and in the racing region (k = 0, c = 1 runs)")
print("   omega_0 = r * (discounted time at the tie, starting from the tie); racing = gaps where the follower is at the cap")
files = sorted(glob.glob('../equilibria/eq_*.npz')) + ['../equilibrium_theta1/eq_c1th1k0_p0.00015.npz']
for fn in files:
    d = np.load(fn)
    if float(d['kap']) != 0 or float(d['p']) > 2e-4 or float(d['c']) != 1: continue
    o = chain(d); p, r, c, mu, pl, pf, eL, eF, L = (o[k] for k in ('p', 'r', 'c', 'mu', 'pl', 'pf', 'eL', 'eF', 'L'))
    C1 = lambda e: c*e*e/2
    w = r*mu; A = r*L[0] - pf.min()
    f = pl + pf - C1(eL) - C1(eF); f[0] = 2*pl[0] - 2*C1(eL[0])
    MF = int(np.argmin(eF[1:] >= 2*(1 - 1e-9))) + 1
    wR = w[1:MF].sum(); wD = w[MF:].sum(); fR = np.sum(w[1:MF]*f[1:MF])/wR; fD = np.sum(w[MF:]*f[MF:])/wD
    s0 = (w[0]*f[0] + (1 - w[0])*fD - 2*pf.min())/(fD - fR)
    print(f"  {os.path.basename(fn)}: theta={r/p:.4f} p={p:.1e} A={A:.4f} omega_0/sqrt(p)={w[0]/np.sqrt(p):.3f} racing share={wR:.4f}; "
          f"mean industry flow: tie {f[0]:.3f}, racing {fR:.3f}, beyond {fD:.4f}; racing share at which A = 0 with these flows: {s0:.3f}")

print("\n5. Shooting map, first run (theta = 1/16, p = 1.5e-4): Remark on the small-D end")
pl, pf = profits(1.21, 4.0, 300); dpi1 = float(pf[1] - pf[-1])
fn = 'shooting_c1th16k0_p0.00015.txt'
rowsS = [l for l in open(fn) if not l.startswith('#')]
ok = np.array([[float(v) for v in l.split()] for l in rowsS if 'failed' not in l])
bad = [float(l.split()[0]) for l in rowsS if 'failed' in l]
p_, th_ = 1.5e-4, 1/16; r_ = th_*p_
D, rho, A = ok[:, 0], ok[:, 1], ok[:, 2]
br = A - dpi1 - D*D/2 - r_*D
print(f"  delta pi_1 = {dpi1:.5f}; smallest solved D = {D.min():.4f}; failed solves at D = {bad}")
pos = D[br > 0]
print(f"  bracket A(D) - delta pi_1 - D^2/2 - r D: positive at every solved D <= {pos.max():.4f} ({pos.size} points), "
      f"negative at every solved D >= {D[br <= 0].min():.4f}; all positive points lie below all negative ones: {pos.max() < D[br <= 0].min()}")
sm = D <= 0.34
print(f"  for solved D <= 0.34: A(D) between {A[sm].min():.4f} and {A[sm].max():.4f}; bracket between {br[sm].min():.4f} and {br[sm].max():.4f}")
for Dq in (0.337, 0.1, 0.06):
    i = int(np.argmin(np.abs(D - Dq)))
    print(f"    D={D[i]:.4f}: rho={rho[i]:.4f}, A={A[i]:.5f}, bracket={br[i]:+.4f}, eta_1 d_2 = rho - bracket = {rho[i]-br[i]:.4f}")
print(f"  largest rho on the run: {rho.max():.1f} at D = {D[np.argmax(rho)]:.3f}")
print(f"  every MPE with kappa = 0: A <= delta pi_1 + d1^2/2 + r d1.  With r <= 1e-5: d1 < 0.06 forces A < "
      f"{dpi1 + 0.06**2/2 + 1e-5*0.06:.4f};  A >= 0.20 forces d1 >= {brentq(lambda x: dpi1 + x*x/2 + 1e-5*x - 0.20, 0, 1):.3f}")
print("  smallest rho away from the MPE on each run (first 5 grid points next to the MPE left out):")
for f2 in sorted(glob.glob('shooting_*.txt')):
    X = np.array([[float(v) for v in l.split()] for l in open(f2) if not l.startswith('#') and len(l.split()) == 6])
    X = X[6:]
    j = int(np.argmin(X[:, 1]))
    print(f"    {f2}: min rho = {X[j, 1]:.3g} at D = {X[j, 0]:.4g}; rho > 0 at all {len(X)} points: {bool(np.all(X[:, 1] > 0))}")

print("\n6. Stored equilibria: number, largest last change of efforts, and solves that stopped at the iteration cap")
E = sorted(glob.glob('../equilibria/eq_*.npz'))
caps = []
for f2 in sorted(glob.glob('../equilibria/make_equilibria_*.txt')):
    for l in open(f2):
        if 'it=99999' in l: caps.append((l.split(' rV0')[0].strip(), float(l.split('d=')[1].split()[0])))
print(f"  {len(E)} files; largest stored last change d = {max(float(np.load(f2)['d']) for f2 in E):.2e}")
print(f"  solves stopped at the cap of 99999 iterations: {len(caps)}; their last change d from {min(c[1] for c in caps):.1e} to {max(c[1] for c in caps):.1e}")
for c in caps: print("    ", c[0], f"d={c[1]:.1e}")

print("\n7. Theorem 5, stored certificate at p = 0: kinks with a positive enclosure of dg/dr on both pieces")
P0 = os.path.join(HERE, "project", "certificates_p0")
ks = []; nint = 0
for f2 in sorted(glob.glob(os.path.join(P0, "cert_p0_N200_r*.json"))):
    iv = json.load(open(f2))["intervals"]; nint += len(iv)
    for a, b in zip(iv, iv[1:]):
        if a.get("kind", "").startswith("kinkA"): ks.append((a["r_lo"], a["dg"][0] > 0 and b["dg"][0] > 0))
ks.sort()
posk = [r for r, okk in ks if okk]
print(f"  stored run: intervals {nint}, kinks {len(ks)}; kinks with dg/dr > 0 certified: {len(posk)}, the smallest at r = {min(posk):.7f}; "
      f"largest kink without: r = {max(r for r, okk in ks if not okk):.7f}")

print("\n8. Table 4, last column: floor divided by the smallest limit growth rate on the theta range of the row")
gl = {th: model(th, 0.0)['g'] for th in (1/16, 1/4, 1.0)}
print(f"  g_lim(1/16,0) = {gl[1/16]:.4f}, g_lim(1/4,0) = {gl[1/4]:.4f}, g_lim(1,0) = {gl[1.0]:.4f}")
for (Amin, rng, fl, th) in ((0.10, '[1/16,1]', 0.00248, 1.0), (0.10, '[1/16,1/4]', 0.00498, 1/4), (0.10, '{1/16}', 0.01003, 1/16),
                            (0.20, '[1/16,1]', 0.00494, 1.0), (0.20, '[1/16,1/4]', 0.00992, 1/4), (0.05, '[1/16,1]', 0.00087, 1.0)):
    print(f"  A_min={Amin:.2f} theta in {rng}: floor {fl:.5f} / {gl[th]:.4f} = {100*fl/gl[th]:.1f}%")
print(f"  p_1 = 1e-8, A_min = 0.10, theta in [1/16,1]: floor 0.00381 / {gl[1.0]:.4f} = {100*0.00381/gl[1.0]:.1f}%")
kl = 0.01*lnl
print(f"\n9. Arithmetic: kappa ln(lambda) = {kl:.7f}; 0.00607/0.0021245 = {0.00607/0.0021245:.3f}; 0.0021245/(kappa ln lambda) = {0.0021245/kl:.4f}; "
      f"0.0019450/(kappa ln lambda) = {0.0019450/kl:.4f}; 0.0021245/0.00607 = {0.0021245/0.00607:.3f}")
