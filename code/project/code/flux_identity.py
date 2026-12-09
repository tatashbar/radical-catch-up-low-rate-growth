# (1) the flux identity g = lnl*[kap(1-mu0) + sum_{s>=1} mu_s (1+(s-1)p) eF_s] on all stored equilibria;
# (2) is the follower's gain G_s minimised at the deepest gap (Lemma G candidate)? (3) eF_inf vs BR(y*(rV0)).
import glob, numpy as np
lnl = np.log(1.21)
worst_id = 0; worst_G = np.inf; worst_e = 0; n = 0
for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
    d = np.load(fn); p = float(d['p']); r = float(d['r']); c = float(d['c']); kap = float(d['kap']); eb = 2.0
    eL, eF, mu, L, F = d['eL'], d['eF'], d['mu'], d['L'], d['F']; N = len(eL) - 1
    g = lnl*(2*eL[0]*mu[0] + np.sum(mu[1:]*eL[1:]))
    s = np.arange(N + 1)
    # boundary at N: no up-move from N in a truncated chain -> subtract the blocked flux mu_N eL_N
    flux = lnl*(kap*(1 - mu[0]) + np.sum(mu[1:]*(1 + (s[1:] - 1)*p)*eF[1:])) + lnl*mu[N]*eL[N]
    rel = abs(flux - g)/g
    V0 = L[0]; w = V0 - F; G = np.r_[np.nan, (1 - p)*(w[1:] - w[:-1]) + p*w[1:]]
    Gmin_gap = np.nanmin(G[1:N-5]) - G[N-5]
    y = r*V0; th = r/p if p > 0 else np.inf
    ystar = c*(-th + np.sqrt(th*th + 2*y/c)) if p > 0 else np.nan   # quadratic C#: y^2/(2c) + th y = rV0, interior branch
    worst_id = max(worst_id, rel); worst_G = min(worst_G, Gmin_gap); n += 1
    if p > 0 and mu[N-5:].sum() < 1e-8: worst_e = max(worst_e, abs(eF[N-5] - min(ystar/c, eb)))
    if Gmin_gap < -1e-6: print('G not minimised at depth:', fn, f'p={p} r={r} min G - G_deep = {Gmin_gap:.3e}')
print(f'{n} equilibria: max relative flux-identity error {worst_id:.2e}; min over s of (G_s - G_deep) = {worst_G:.3e}; '
      f'max |eF_deep - BR(y*(rV0))| (p>0) = {worst_e:.2e}')
