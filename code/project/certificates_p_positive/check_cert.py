# Consistency checker: JSON vs log, coverage of [0, Theta*p], sign of all dg/dr upper bounds, summary fields.
# usage: python3 check_cert.py cert_p0.05_N200_T64[.json] ...
import sys, json, re
def check(base):
    base = base.replace('.json', '')
    d = json.load(open(base + '.json')); iv = d['intervals']; p = float(d['p']); R = d['Theta']*p
    errs = []
    # coverage: normal intervals chain; kinkA/kinkB pairs share [r_d, r_c]
    r = 0.0; k = 0; nk = 0
    while k < len(iv):
        L = iv[k]
        if L['kind'] == 'normal':
            if L['r_lo'] != r: errs.append(f"gap at {k}: {r} vs {L['r_lo']}")
            r = L['r_hi']; k += 1
        else:
            B = iv[k+1]
            if not (L['kind'].startswith('kinkA') and B['kind'].startswith('kinkB') and L['r_lo'] == B['r_lo'] == r
                    and L['r_hi'] == B['r_hi']): errs.append(f"bad kink pair at {k}")
            r = L['r_hi']; k += 2; nk += 1
    if abs(r - R) > 1e-15*R: errs.append(f"end {r} != {R}")
    if iv[0]['r_lo'] != 0.0: errs.append("does not start at 0")
    if not all(L['dg'][1] < 0 for L in iv): errs.append("some dg upper >= 0")
    mx = max(L['dg'][1] for L in iv); mn = min(L['dg'][0] for L in iv)
    for key, val in (('n_intervals', len(iv)), ('n_kinks', nk), ('max_dg_upper', mx), ('min_dg_lower', mn),
                     ('g_at_0', iv[0]['g']), ('g_at_end', iv[-1]['g'])):
        if d.get(key) != val: errs.append(f"{key}: json {d.get(key)} vs recomputed {val}")
    # log lines
    lines = [l for l in open(base + '.log') if l.startswith('[')]
    if len(lines) != len(iv): errs.append(f"log has {len(lines)} interval lines, json {len(iv)}")
    pat = re.compile(r"theta \[([^,]+),([^\]]+)\] g in \[([^,]+),([^\]]+)\] dg/dr in \[([^,]+),([^\]]+)\]")
    for l, L in zip(lines, iv):
        m = pat.search(l)
        want = (f"{L['theta_lo']:.9f}", f"{L['theta_hi']:.9f}", f"{L['g'][0]:.9f}", f"{L['g'][1]:.9f}",
                f"{L['dg'][0]:.6g}", f"{L['dg'][1]:.6g}")
        if m is None or m.groups() != want: errs.append(f"log/json mismatch: {l.strip()[:80]}"); break
    print(f"{base}: p={d['p']} N={d['N']} theta=[{iv[0]['theta_lo']},{iv[-1]['theta_hi']}] intervals={len(iv)} "
          f"(normal {sum(L['kind']=='normal' for L in iv)}, kink pieces {sum(L['kind']!='normal' for L in iv)}) kinks={nk} "
          f"max dg/dr upper={mx:.6g} min dg/dr lower={mn:.6g} g(0) in {iv[0]['g']} g(end) in {iv[-1]['g']} "
          f"Ms={sorted(set(L.get('M') for L in iv if L.get('M')))[:1]}..{sorted(set(L.get('M') for L in iv if L.get('M')))[-1:]} "
          f"maxT={max((L.get('tailT') or 0) for L in iv):.3g} -> {'OK' if not errs else 'ERRORS: ' + '; '.join(errs[:5])}")
    return not errs
if __name__ == "__main__":
    ok = all([check(b) for b in sys.argv[1:]]); sys.exit(0 if ok else 1)
