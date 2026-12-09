# Merge theta-segments of an infinite-chain certificate into one JSON + log, after checking each junction:
# the solution certified on the first interval of segment k+1 must lie in the uniqueness box (finite block) and the
# tail uniqueness ball of the last interval of segment k at the common r, or vice versa (same test as within a run).
# usage: python3 merge_segments.py p out_base seg_base1 seg_base2 ...
import sys, json, pickle
import run_inf as RI, run_cert2 as RC
p = sys.argv[1]; out = sys.argv[2]; segs = sys.argv[3:]
D = [json.load(open(b + '.json')) for b in segs]
junctions = []
for k in range(len(segs) - 1):
    A = pickle.load(open(segs[k] + '.ckpt', 'rb'))['prev']
    B = pickle.load(open(segs[k+1] + '.first', 'rb'))
    rA = D[k]['intervals'][-1]['r_hi']; rB = D[k+1]['intervals'][0]['r_lo']
    assert rA == rB, (rA, rB)
    assert abs(A['rm'] + A['h'] - rA) < 1e-12*rA and abs(B['rm'] - B['h'] - rB) < 1e-12*rB
    ok1 = RC.glue_ok(A, B, rA); ok2 = RC.glue_ok(B, A, rA)      # glue_ok is the tail-aware version (run_inf)
    junctions.append(dict(theta=rA/float(p), A_contains_B=ok1, B_contains_A=ok2))
    print("junction theta=%.6f: last(seg%d) contains first(seg%d): %s; converse: %s" % (rA/float(p), k, k+1, ok1, ok2))
    if not (ok1 or ok2): sys.exit("junction check failed")
lg = [L for d in D for L in d['intervals']]
summ = dict(p=p, N=D[0]['N'], c=1.0, eta_bar=2.0, kappa="0.01", lam="1.21", sigma=4.0, Theta=D[-1]['Theta'],
            r_end=D[-1]['r_end'], complete=True, n_intervals=len(lg),
            n_normal=sum(L['kind'] == 'normal' for L in lg), n_kink_pieces=sum(L['kind'] != 'normal' for L in lg),
            n_kinks=sum(d['n_kinks'] for d in D), n_rejected=sum(d['n_rejected'] for d in D),
            max_dg_upper=max(L['dg'][1] for L in lg), min_dg_lower=min(L['dg'][0] for L in lg),
            covered_theta=[lg[0]['theta_lo'], lg[-1]['theta_hi']], g_at_0=lg[0]['g'], g_at_end=lg[-1]['g'],
            seconds=sum(d['seconds'] for d in D), chunks=sum(d['chunks'] for d in D), segments=segs, junctions=junctions,
            intervals=lg)
json.dump(summ, open(out + '.json', 'w'), indent=1)
R = RI.RunnerInf.__new__(RI.RunnerInf)
with open(out + '.log', 'w') as f:
    f.write(f"# p={p} N={summ['N']} Theta={summ['Theta']:g} c=1 eta_bar=2 kappa=0.01 lambda=1.21 sigma=4 (merged: {' '.join(segs)})\n")
    for L in lg: f.write(R.line(L) + "\n")
    f.write("DONE " + json.dumps({k: v for k, v in summ.items() if k != 'intervals'}) + "\n")
print("merged", out, len(lg), "intervals")
