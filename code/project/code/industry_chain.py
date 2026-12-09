# Exclusion interval for d1, industry chain and tie share, on the stored runs.
# A: Proposition X' restated as an exclusion interval for d1, per run.
# B: the industry chain (Lemma IV), the two effort-balance identities and the tie identity, on the k = 0 runs.
# C: discounted occupation by region and the tie share w0 / sqrt(p).
import glob, numpy as np
from lf_solve import profits
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):   # band_on_runs prints its own tables on import
    from band_on_runs import propX
from occupation import chain
def C1(e, c): return c*e*e/2
def Csharp(x, c=1.0, eb=2.0):  # max over 0<=e<=eb of e x - c e^2/2
    e = min(max(x/c, 0.0), eb); return e*x - c*e*e/2

files = sorted(glob.glob('../equilibria/eq_*.npz'))
print('A. Excluded interval for d1 from Proposition X\' (inputs: the run\'s A, theta, p; d1 treated as unknown)')
for fn in files:
    d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap']); c = float(d['c'])
    if c != 1 or kap != 0 or p > 1e-4: continue
    th = r/p; L, F = d['L'], d['F']; pl, pf = profits(1.21, 4.0, len(L) - 1); A = r*L[0] - pf.min()
    grid = np.unique(np.r_[np.arange(10, 400), np.geomspace(400, 2/np.sqrt(p), 3000)].astype(float))
    bad = []   # d1 values for which the hypotheses hold and the conclusion contradicts d1 itself
    for x in grid:
        b = propX(x, A, th, p)
        bad.append(b is not None and np.sqrt(p)*x < b['y'])
    bad = np.array(bad)
    if not bad.any(): print(f'  th={th:.4f} p={p:.1e}: nothing excluded'); continue
    i0 = int(np.argmax(bad)); i1 = i0 + int(np.argmin(bad[i0:])) if not bad[i0:].all() else len(grid)
    hole = (~bad[i0:i1]).any()
    lo, hi = grid[i0], grid[i1 - 1]
    print(f'  th={th:.4f} p={p:.1e} A={A:.4f}: d1 not in [{lo:.0f}, {hi:.0f}] = [{lo:.0f}, {np.sqrt(p)*hi:.3f}/sqrt(p)]'
          f'{" (with gaps)" if hole else ""}; actual d1 = {F[0]-F[1]:.0f} = {np.sqrt(p)*(F[0]-F[1]):.3f}/sqrt(p)')

print('\nB. Industry chain identities (k = 0 runs, p <= 1e-4)')
print('   S0 = 2 V0;  E1: sum_{s>=1} w_s (C(eF_s) + A - dpi_s) = 2 eta0 w0 d1;  E2: sum_{s>=1} w_s (pi_s - C(eL_s) - r V0) = 2 eta0 w0 x;')
print('   tie: A = pi0 - pi_(-inf) + C#(x) - eta0 d1, i.e. with the tie at the cap A = pi0 - pi_(-inf) - 2 + 2 (S1 - S0)')
rows = []
for fn in files:
    d = np.load(fn); kap = float(d['kap'])
    if kap != 0 or float(d['p']) > 1e-4: continue
    o = chain(d); p, r, c, mu, pl, pf, eL, eF, L, F, N = (o[k] for k in ('p', 'r', 'c', 'mu', 'pl', 'pf', 'eL', 'eF', 'L', 'F', 'N'))
    th = r/p; w = r*mu; s = np.arange(N + 1); V0 = L[0]; A = r*V0 - pf.min(); x = L[1] - L[0]; d1 = F[0] - F[1]; eta0 = eL[0]
    dpi = pf - pf[-1]; f = pl + pf - C1(eL, c) - C1(eF, c); f[0] = 2*pl[0] - 2*C1(eL[0], c)
    rS0 = np.sum(w*f)
    E1 = np.sum(w[1:]*(C1(eF[1:], c) + A - dpi[1:])) / (2*eta0*w[0]*d1)
    E2 = np.sum(w[1:]*(pl[1:] - C1(eL[1:], c) - r*V0)) / (2*eta0*w[0]*x)
    tie = pl[0] - pf.min() + Csharp(x, c) - eta0*d1
    S1S0 = (L[1] + F[1]) - 2*V0
    MF = int(np.argmin(eF[1:] >= 2*(1 - 1e-9))) + 1
    wR = w[1:MF].sum(); wD = w[MF:].sum()
    fR = np.sum(w[1:MF]*f[1:MF])/wR; fD = np.sum(w[MF:]*f[MF:])/wD
    print(f'  c={c:g} th={th:.4f} p={p:.1e}: rS0/(2rV0)-1={rS0/(2*r*V0)-1:.1e}; E1 ratio-1={E1-1:.1e}; E2 ratio-1={E2-1:.1e}; '
          f'tie identity A={tie:.6f} vs {A:.6f}; eta0={eta0:g}, x={x:.1f}, d1={d1:.1f}, S1-S0={S1S0:.4f}')
    print(f'      shares: tie w0={w[0]:.2e} (w0/sqrt p={w[0]/np.sqrt(p):.3f}), racing [1,M_F) {wR:.4f}, rest {wD:.4f};  mean flow: tie {f[0]:.3f}, racing {fR:.3f}, rest {fD:.4f};'
          f'  2(A+pi_-inf) = {2*(A+pf.min()):.4f} = {w[0]*f[0]+wR*fR+wD*fD:.4f}')

print('\nC. Excluded interval for d1 as a function of (A, theta) at p = 1e-6 (Proposition X\', d1 unknown)')
p = 1e-6
for A in (0.05, 0.1, 0.2):
    for th in (1/16, 1/4, 1.0):
        grid = np.unique(np.r_[np.arange(3, 600), np.geomspace(600, 2/np.sqrt(p), 1500)].astype(float))
        bad = np.array([(lambda b: b is not None and np.sqrt(p)*x < b['y'])(propX(x, A, th, p)) for x in grid])
        if not bad.any(): print(f'  A={A:.2f} th={th:.4f}: nothing excluded'); continue
        i0 = int(np.argmax(bad)); i1 = i0 + int(np.argmin(bad[i0:])) if not bad[i0:].all() else len(grid)
        print(f'  A={A:.2f} th={th:.4f}: d1 not in [{grid[i0]:.0f}, {np.sqrt(p)*grid[i1-1]:.3f}/sqrt(p)]{" (with gaps)" if (~bad[i0:i1]).any() else ""}')
