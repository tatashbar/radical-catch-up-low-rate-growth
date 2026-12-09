"""Lemma 1 (tie floor) and Proposition 2 (ray floor), evaluated in the calibration.
x_low(r) is the positive root of (r + kappa + etabar) x + x^2/(2c) = pi_1 - pi_0 (quadratic cost, x <= c etabar),
eta_low = min(etabar, x_low/c), and the ray floor is ln(lam) * 2 eta_low kappa / (2 eta_low + kappa).
Run from this directory: python3 tie_floor.py > tie_floor.out
"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "project", "code"))
from lf_solve import profits
lam, kap, eb = 1.21, 0.01, 2.0
pl, pf = profits(lam, 4.0, 300)
dpi = float(pl[1] - pl[0]); lnl = math.log(lam)
print(f"pi_0={pl[0]:.4f} pi_1={pl[1]:.5f} pi_-1={pf[1]:.5f} pi_inf={pl[-1]:.4f} pi_-inf={pf[-1]:.2e} kappa*lnl={kap*lnl:.5f}")
for c in (1.0, 3.0):
    for rbar in (0.0, 1.0):
        b = rbar + kap + eb
        x = (-b + math.sqrt(b * b + 2 * dpi / c)) * c        # root of x^2/(2c) + b x - dpi = 0
        el = min(eb, x / c)
        floor = lnl * 2 * el * kap / (2 * el + kap)
        print(f"c={c:g} rbar={rbar:g}: x_low={x:.5f} eta_low={el:.4f} ray floor={floor:.5f} ({floor/(kap*lnl):.2f} x kappa lnl)")
