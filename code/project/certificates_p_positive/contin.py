import numpy as np, t3core as T
def branch(M, thetas, z_start=None, th_start=1.0, step=0.85, verbose=False):
    """Continuation in theta from th_start (PI start) through sorted list thetas; returns dict th->z."""
    p=M.p
    if z_start is None:
        z_start,_=M.from_pi(th_start*p); z_start,nf=M.newton(z_start,th_start*p); assert nf<1e-11,nf
    out={}
    for side in [sorted([t for t in thetas if t<=th_start],reverse=True), sorted([t for t in thetas if t>th_start])]:
        z=z_start.copy(); th=th_start
        for tgt in side:
            while th!=tgt:
                nxt = tgt if abs(tgt-th)<=0.15*max(th,0.02) or (tgt<th and th*step<=tgt) or (tgt>th and th/step>=tgt) else (max(th*step,tgt) if tgt<th else min(th/step,tgt))
                if tgt<th and th<0.02: nxt=tgt
                zn,nf=M.newton(z,nxt*p,maxit=100)
                if nf>1e-11:
                    step=step**0.5 if step<0.99 else step
                    if step>0.995: raise RuntimeError(f"continuation failed at th={nxt}, nf={nf}")
                    continue
                z,th=zn,nxt
            out[tgt]=z.copy()
    return out
