# Point enclosures of g at r = 0 and r = 64p for the INFINITE chain: certify_inf on [0, eps] and [64p - eps, 64p]
# (eps = 1e-9 p) and check that each lies on the certified branch (glue with the first / last interval of the run).
# usage: python3 endpoints.py p first_base last_base   -> appends to endpoints.json / endpoints.log
import sys, json, pickle, os, numpy as np
import cert as CE, contin as CO, t3core as T, cert_inf as CI, run_inf as RI, run_cert2 as RC
p_str, first_base, last_base = sys.argv[1:4]; p = float(p_str); N = 200
first = pickle.load(open(first_base + '.first', 'rb')); last = pickle.load(open(last_base + '.ckpt', 'rb'))['prev']
out = {}
for th, ref in ((0.0, first), (64.0, last)):
    C = CE.Consts(p_str, N); zf = CO.branch(T.Model(N=N, p=p), [th])[th]
    C.Mf = CI.InfMf(N, p); r = th*p; eps = 1e-9*p
    z, nf = C.Mf.newton(zf, r)
    lo, hi = (0.0, eps) if th == 0 else (r - eps, r)
    res = CI.certify_inf(C, z, lo, hi)
    g_on_branch = bool(res['ok'] and (RC.glue_ok(ref, res, r) or RC.glue_ok(res, ref, r)))
    out[f"theta={th:g}"] = dict(r_interval=[lo, hi], ok=bool(res['ok']), why=res['why'], g=res.get('g'), dg=res.get('dg'),
                                glued_to_run=g_on_branch, M=res.get('M'))
    print(p_str, th, out[f"theta={th:g}"], flush=True)
db = json.load(open('endpoints.json')) if os.path.exists('endpoints.json') else {}
db[p_str] = out; json.dump(db, open('endpoints.json', 'w'), indent=1)
with open('endpoints.log', 'a') as f:
    for k, v in out.items(): f.write(f"p={p_str} {k}: r in {v['r_interval']} ok={v['ok']} glued={v['glued_to_run']} g in {v['g']} dg/dr in {v['dg']} M={v['M']}\n")
