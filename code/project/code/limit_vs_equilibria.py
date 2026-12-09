# (a) the first-order corrected limit g_lim + lnl*kap*M against the stored equilibria;
# (b) Theorem V's floor lnl*H(e_inf(A)) with e_inf = BR(y*(A)), at A = actual rV0 and at A = the limit's theta*v.
import sys, glob, numpy as np
sys.path.insert(0, '../limit'); from limit import model
import floor_constants as M3
lnl = np.log(1.21); eb = 2.0; c = 1.0
def e_inf(A, th): y = c*(-th + np.sqrt(th*th + 2*A/c)); return min(y/c, eb)
def Hf(f, el, kap): return 2*el*(kap + f)/(2*el + kap + f)
rows = []
for fn in sorted(glob.glob('../equilibria/eq_*.npz')):
    d = np.load(fn); p = float(d['p']); r = float(d['r']); kap = float(d['kap'])
    if p <= 0 or p > 1e-4 or float(d['c']) != 1: continue
    eL, eF, mu = d['eL'], d['eF'], d['mu']
    g = lnl*(2*eL[0]*mu[0] + np.sum(mu[1:]*eL[1:]))
    k, th = kap/np.sqrt(p), r/p
    R = model(th, k)
    M3.kap = kap; el = M3.eta_low(r, c)
    A = r*float(d['L'][0])
    rows.append((k, th, p, kap, g, R['g'], R['g'] + lnl*kap*R['atom'], lnl*Hf(e_inf(A, th), el, kap), lnl*Hf(R['e'], el, 0.0)))
print(' k      theta    p       kap    g_eq    g_lim   g_lim+lnl*kap*M  ratio   floor(V, A=rV0)  floor(V, A=lim, kap->0)')
for k, th, p, kap, g, gl, gc, fv, fl in sorted(rows):
    print(f'{k:6.2f} {th:7.4f} {p:.1e} {kap:.3f}  {g:.4f}  {gl:.4f}  {gc:.4f}  {g/gc:.3f}  {fv:.4f}  {fl:.4f}')
