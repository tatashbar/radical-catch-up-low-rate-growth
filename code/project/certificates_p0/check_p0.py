# Checker of the p = 0 certificate: (1) each segment JSON: coverage of [r_a, r_b] with no gaps (normal intervals chain, kinkA/kinkB pairs
# share one interval), JSON vs log consistency, summary fields recomputed; (2) junctions between segments: the last
# certified piece of the lower segment and the first piece of the upper segment are glued at the common point by a
# rigorous re-check (finite-block box inclusion and tail-ball inclusion, either direction); (3) overall bounds.
# usage: python3 check_p0.py   (reads cert_p0_N200_r*.json in this folder)
import glob, json, pickle, re, sys, numpy as np
import run_cert2 as RC, run_inf as RI

def glue(A, B, r):
    return (RC.glue_ok(A, B, r) and RI.tail_in_ball(A, B, r)) or (RC.glue_ok(B, A, r) and RI.tail_in_ball(B, A, r))

def check_seg(base):
    d = json.load(open(base + '.json')); iv = d['intervals']; errs = []
    r = d['r_a']; k = 0; nk = 0
    while k < len(iv):
        L = iv[k]; kind = L.get('kind', 'normal')
        if kind == 'normal':
            if L['r_lo'] != r: errs.append(f"gap at {k}: {r!r} vs {L['r_lo']!r}")
            if not L['r_hi'] > L['r_lo']: errs.append(f"empty interval at {k}")
            r = L['r_hi']; k += 1
        else:
            B = iv[k+1] if k + 1 < len(iv) else {}
            if not (kind.startswith('kinkA') and B.get('kind', '').startswith('kinkB') and kind[5:] == B['kind'][5:]
                    and L['r_lo'] == B['r_lo'] == r and L['r_hi'] == B['r_hi']): errs.append(f"bad kink pair at {k}")
            r = L['r_hi']; k += 2; nk += 1
    if r != d['r_b']: errs.append(f"end {r!r} != {d['r_b']!r}")
    for key, val in (('n_intervals', len(iv)), ('max_g_upper', max(L['g'][1] for L in iv)),
                     ('min_g_lower', min(L['g'][0] for L in iv)), ('max_tailT', max(L['tailT'] for L in iv))):
        if d.get(key) != val: errs.append(f"{key}: json {d.get(key)} vs {val}")
    if not all(L['g'][0] <= L['g'][1] for L in iv): errs.append("empty g enclosure")
    lines = [l for l in open(base + '.log') if l.startswith('[')]
    if len(lines) != len(iv): errs.append(f"log {len(lines)} lines vs json {len(iv)}")
    pat = re.compile(r"g in \[([^,]+),([^\]]+)\]")
    for l, L in zip(lines, iv):
        m = pat.search(l)
        if m is None or m.groups() != (f"{L['g'][0]:.10f}", f"{L['g'][1]:.10f}"): errs.append("log/json g mismatch"); break
    dgs = [L['dg'] for L in iv if L.get('dg') is not None]
    return d, nk, dgs, errs

bases = sorted({f[:-5] for f in glob.glob('cert_p0_N200_r*.json')}, key=lambda b: json.load(open(b + '.json'))['r_a'])
allok = True; segs = []
for b in bases:
    d, nk, dgs, errs = check_seg(b); segs.append((b, d))
    allok &= not errs
    print(f"{b}: r=[{d['r_a']},{d['r_b']}] intervals={d['n_intervals']} kinks={nk} max g upper={d['max_g_upper']:.10f} "
          f"min g lower={d['min_g_lower']:.10f} maxT={d['max_tailT']:.3g} dg recorded on {len(dgs)} pieces"
          + (f" (range [{min(x[0] for x in dgs):.4g},{max(x[1] for x in dgs):.4g}])" if dgs else "")
          + f" -> {'OK' if not errs else 'ERRORS: ' + '; '.join(errs[:4])}")
# junctions
for (b1, d1), (b2, d2) in zip(segs[:-1], segs[1:]):
    if d1['r_b'] != d2['r_a']: print(f"GAP between {b1} and {b2}"); allok = False; continue
    A = pickle.load(open(b1 + '.ckpt', 'rb'))['prev']; B = pickle.load(open(b2 + '.first', 'rb'))
    ok = glue(A, B, d1['r_b']); allok &= ok
    print(f"junction r={d1['r_b']}: glued={ok}")
iv = [L for _, d in segs for L in d['intervals']]
ra, rb = segs[0][1]['r_a'], segs[-1][1]['r_b']
nk = sum(1 for L in iv if L.get('kind', 'normal').startswith('kinkA'))
gmax = max(L['g'][1] for L in iv); gmin = min(L['g'][0] for L in iv)
print(f"SUMMARY p=0 r in [{ra}, {rb}]: segments={len(segs)} intervals={len(iv)} kinks={nk} max g upper={gmax:.10f} "
      f"min g lower={gmin:.10f} g(r_a) in {iv[0]['g']} g(r_b) in {iv[-1]['g']} max tail T={max(L['tailT'] for L in iv):.3g} "
      f"M range {min(L['M'] for L in iv)}..{max(L['M'] for L in iv)} bound 0.00607 holds: {gmax < 0.00607} -> {'OK' if allok else 'ERRORS'}")
sys.exit(0 if allok else 1)
