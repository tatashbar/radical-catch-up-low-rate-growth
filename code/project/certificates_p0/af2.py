# Quadratic affine forms in one noise symbol Delta in [-h,h]:  x = c0 + Delta c1 + Delta^2 c2 + E  (E interval).
# Every float rounding error is pushed into E (|fl(t)-t| <= u|t| <= 1.0000001 u |fl(t)|, we use 2.1u|fl(t)| + TINY).
import numpy as np
from iv import IV, dn, up, u, TINY

class AFctx:
    def __init__(s, h):
        s.h = float(h); s.h2 = up(s.h*s.h); s.h3 = up(s.h2*s.h); s.h4 = up(s.h2*s.h2)

def _err(x): return up(2.1*u*np.abs(x)) + TINY

class AF:
    __slots__ = ("c0", "c1", "c2", "E", "ctx")
    def __init__(s, ctx, c0, c1=None, c2=None, E=None):
        s.ctx = ctx; s.c0 = np.asarray(c0, float); one = np.ones_like(s.c0)
        s.c1 = np.zeros_like(s.c0) if c1 is None else np.asarray(c1, float)*one
        s.c2 = np.zeros_like(s.c0) if c2 is None else np.asarray(c2, float)*one
        s.E = IV(np.zeros_like(s.c0)) if E is None else IV(E.lo*one, E.hi*one)
    @staticmethod
    def const(ctx, X):
        if not isinstance(X, IV): X = IV(np.asarray(X, float))
        m = 0.5*X.lo + 0.5*X.hi
        return AF(ctx, m, None, None, IV(dn(X.lo - m), up(X.hi - m)))
    def _wrap(s, o):
        if isinstance(o, AF): return o
        return AF.const(s.ctx, o if isinstance(o, IV) else IV(np.asarray(o, float)))
    def __add__(s, o):
        o = s._wrap(o); c = s.ctx
        c0 = s.c0 + o.c0; c1 = s.c1 + o.c1; c2 = s.c2 + o.c2
        err = up(_err(c0) + up(_err(c1)*c.h) + up(_err(c2)*c.h2))
        return AF(c, c0, c1, c2, s.E + o.E + IV(-err, err))
    __radd__ = __add__
    def __neg__(s): return AF(s.ctx, -s.c0, -s.c1, -s.c2, -s.E)
    def __sub__(s, o): return s + (-s._wrap(o))
    def __rsub__(s, o): return s._wrap(o) - s
    def poly_hull(s):
        c = s.ctx
        w = up(c.h*np.abs(s.c1)); q = up(c.h2*np.abs(s.c2))
        lo = dn(dn(s.c0 - w) + np.minimum(0.0, -q*(s.c2 < 0)))
        hi = up(up(s.c0 + w) + np.maximum(0.0, q*(s.c2 > 0)))
        return IV(lo, hi)
    def hull(s):
        P = s.poly_hull(); return IV(dn(P.lo + s.E.lo), up(P.hi + s.E.hi))
    def __mul__(s, o):
        o = s._wrap(o); c = s.ctx
        a0, a1, a2, b0, b1, b2 = s.c0, s.c1, s.c2, o.c0, o.c1, o.c2
        c0 = a0*b0
        p1 = a0*b1; p2 = a1*b0; c1 = p1 + p2
        q1 = a0*b2; q2 = a1*b1; q3 = a2*b0; c2 = (q1 + q2) + q3
        e1 = up(_err(p1) + _err(p2) + _err(c1))
        e2 = up(_err(q1) + _err(q2) + _err(q1+q2) + _err(q3) + _err(c2))
        err = up(_err(c0) + up(e1*c.h) + up(e2*c.h2))
        t3 = IV(a1)*IV(b2) + IV(a2)*IV(b1)
        t3m = up(t3.mag()*c.h3)
        t4 = IV(a2)*IV(b2)*IV(0.0, c.h4)
        E = IV(-t3m, t3m) + t4 + s.poly_hull()*o.E + o.poly_hull()*s.E + s.E*o.E + IV(-err, err)
        return AF(c, c0, c1, c2, E)
    __rmul__ = __mul__
    def __getitem__(s, k): return AF(s.ctx, s.c0[k], s.c1[k], s.c2[k], s.E[k])

def af_concat(lst):
    ctx = lst[0].ctx
    cat = lambda f: np.concatenate([np.atleast_1d(f(a)) for a in lst])
    return AF(ctx, cat(lambda a: a.c0), cat(lambda a: a.c1), cat(lambda a: a.c2),
              IV(cat(lambda a: a.E.lo), cat(lambda a: a.E.hi)))

def af_where(mask, A, B):
    w = lambda x, y: np.where(mask, x, y)
    return AF(A.ctx, w(A.c0, B.c0), w(A.c1, B.c1), w(A.c2, B.c2), IV(w(A.E.lo, B.E.lo), w(A.E.hi, B.E.hi)))
