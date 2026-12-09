# Summary of the shooting maps (shooting_*.txt): sign of rho on (0.05, D0), its smallest value, where eta0 leaves the cap.
import glob, numpy as np
for f in sorted(glob.glob('shooting_*.txt')):
    head = open(f).readline().strip()
    rows = [l.split() for l in open(f) if not l.startswith('#') and 'failed' not in l]
    a = np.array([[float(x) for x in r[:5]] for r in rows]); D, rho, A, e0 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    inner = D < 0.999*D[0]
    sc = np.sum(np.sign(rho[inner][1:]) != np.sign(rho[inner][:-1]))
    fails = sum('failed' in l for l in open(f))
    cap = D[e0 < 1.999].max() if (e0 < 1.999).any() else float('nan')
    print(f'{f}\n  {head[2:]}\n  points solved {inner.sum()}, D from {D[inner].max():.2f} down to {D[inner].min():.3f}; failed solves {fails}')
    print(f'  rho on that range: min {rho[inner].min():.3e} at D = {D[inner][np.argmin(rho[inner])]:.3f}, sign changes {sc}; A(D) from {A[0]:.4f} to {A[inner].max():.4f}; tie effort below cap for D < {cap:.3f}')
