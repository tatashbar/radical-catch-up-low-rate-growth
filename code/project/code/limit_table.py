# Scaled limit of the kappa = k sqrt(p), r = theta p layer. Tabulates g_lim(theta, k) and inf over theta.
import sys, numpy as np
sys.path.insert(0, 'limit'); from limit import model
ths = np.geomspace(1e-3, 30, 25); ks = [0, 1, 2, 5, 10, 20]
print('theta', *[f'k={k}' for k in ks])
G = {k: [] for k in ks}
prev = {k: (None, None) for k in ks}
for th in ths:
    row = []
    for k in ks:
        R = model(th, k, guess=prev[k])
        if R is None: row.append(float('nan')); continue
        prev[k] = (R['v'], R['xs']); G[k].append(R['g']); row.append(R['g'])
    print(f'{th:9.4g}', *[f'{x:.4f}' for x in row])
for k in ks: print(f'k={k}: min over theta grid of g_lim = {min(G[k]):.4f}  (solved {len(G[k])}/{len(ths)})')
