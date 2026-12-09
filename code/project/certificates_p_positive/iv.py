# Minimal rigorous interval arithmetic on numpy arrays (round-to-nearest + outward nextafter).
# Every elementary IEEE op (+,-,*,/) is correctly rounded, so widening the RN result by one ulp
# outward gives a rigorous enclosure.  Matrix products use a-priori error bounds (Higham):
# |fl(AB)-AB| <= gamma_n |A||B|, valid for any summation order / blocking / FMA used by BLAS.
import numpy as np
INF = np.inf
u = 2.0**-53
TINY = 1e-290          # absolute slack covering underflow / denormal effects in BLAS

def dn(x): return np.nextafter(x, -INF)
def up(x): return np.nextafter(x, INF)

class IV:
    __slots__ = ("lo", "hi")
    def __init__(s, lo, hi=None):
        s.lo = np.asarray(lo, float)
        s.hi = np.asarray(lo if hi is None else hi, float)
    @staticmethod
    def pt(x):  # degenerate interval (x is an exact float)
        return IV(x, x)
    def __add__(s, o):
        o = _c(o); return IV(dn(s.lo+o.lo), up(s.hi+o.hi))
    __radd__ = __add__
    def __neg__(s): return IV(-s.hi, -s.lo)
    def __sub__(s, o):
        o = _c(o); return IV(dn(s.lo-o.hi), up(s.hi-o.lo))
    def __rsub__(s, o): return _c(o) - s
    def __mul__(s, o):
        o = _c(o)
        P = [s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi]
        lo = np.minimum(np.minimum(P[0], P[1]), np.minimum(P[2], P[3]))
        hi = np.maximum(np.maximum(P[0], P[1]), np.maximum(P[2], P[3]))
        # 0*inf not an issue (finite data)
        return IV(dn(lo), up(hi))
    __rmul__ = __mul__
    def __getitem__(s, k): return IV(s.lo[k], s.hi[k])
    def mid(s): return 0.5*s.lo + 0.5*s.hi
    def mag(s): return np.maximum(np.abs(s.lo), np.abs(s.hi))
    def width(s): return s.hi - s.lo
    def hull(s, o): o = _c(o); return IV(np.minimum(s.lo, o.lo), np.maximum(s.hi, o.hi))
    def __repr__(s): return f"IV({s.lo},{s.hi})"

def _c(o):
    if isinstance(o, IV): return o
    o = np.asarray(o, float); return IV(o, o)

def concat(lst): return IV(np.concatenate([np.atleast_1d(a.lo) for a in lst]), np.concatenate([np.atleast_1d(a.hi) for a in lst]))

def from_decimal(x):
    """Enclosure of a decimal constant given as a string or float literal (one ulp each side)."""
    f = float(x); return IV(dn(f), up(f))

def midrad(A):
    """interval -> (mid, rad) with rad a rigorous upper bound of max(hi-mid, mid-lo)."""
    m = 0.5*A.lo + 0.5*A.hi
    r = up(up(np.maximum(A.hi - m, m - A.lo)))
    return m, r

def gamma(n): return n*u/(1 - n*u)

def matmul_abs_upper(A, B):
    """upper bound of A@B for A,B >= 0 (floats)."""
    n = A.shape[-1]
    C = A @ B
    return up(C*(1 + 3*gamma(n+2))) + TINY

def matmul_float_iv(Y, m, r):
    """Y (float matrix) times interval (m +- r) (vector or matrix). Returns (Cmid, Crad) with
    the exact product set contained in Cmid +- Crad."""
    n = Y.shape[-1]
    Cm = Y @ m
    aY = np.abs(Y)
    Crad = matmul_abs_upper(aY, np.abs(m))*(2*gamma(n+2)) + matmul_abs_upper(aY, r)
    Crad = up(Crad) + TINY
    return Cm, Crad
