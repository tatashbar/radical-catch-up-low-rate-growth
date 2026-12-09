"""Data for the paper's two figures. Reads only stored files under code/project/.
The figures are drawn by pgfplots inside the .tex, so this script writes plain
data tables to ../figures/*.dat and the figures are drawn by pgfplots inside the .tex.
Run from this directory:  python3 make_figures.py
"""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(HERE, "project")
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

def thin(r, lo, hi, n=400):
    o = np.argsort(r); r, lo, hi = r[o], lo[o], hi[o]
    # log-spaced thinning: keep one interval per log-r bin
    edges = np.logspace(np.log10(r[0]), np.log10(r[-1]), n + 1)
    idx = np.unique(np.clip(np.searchsorted(r, edges), 0, len(r) - 1))
    return r[idx], lo[idx], hi[idx]

def write(name, r, lo, hi):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("r glo ghi gmid\n")
        for a, b, c in zip(r, lo, hi):
            f.write(f"{a:.6e} {b:.9e} {c:.9e} {0.5*(b+c):.9e}\n")

# Figure 1: certified enclosures of g on the certified branches
summary = []
cert = os.path.join(PROJ, "certificates_p_positive")
for p in ["0.05", "0.02", "0.005", "0.002"]:
    d = json.load(open(os.path.join(cert, f"cert_p{p}_N200_T64_inf.json")))
    iv = [L for L in d["intervals"] if L["r_lo"] > 0]   # the first interval starts at r = 0
    r = np.array([0.5 * (L["r_lo"] + L["r_hi"]) for L in iv])
    lo = np.array([L["g"][0] for L in iv]); hi = np.array([L["g"][1] for L in iv])
    rel = (hi - lo) / lo
    summary.append(f"p={p}: {len(iv)} intervals with r>0, r in [{r.min():.3g},{r.max():.3g}], "
                   f"median rel. width {np.median(rel):.2e}, max rel. width {rel.max():.2e}")
    write(f"cert_p{p}.dat", *thin(r, lo, hi))
rr, l0, h0 = [], [], []
for f in glob.glob(os.path.join(PROJ, "certificates_p0", "cert_p0_N200_r*.json")):
    for L in json.load(open(f))["intervals"]:
        rr.append(0.5 * (L["r_lo"] + L["r_hi"])); l0.append(L["g"][0]); h0.append(L["g"][1])
rr, l0, h0 = map(np.array, (rr, l0, h0)); rel = (h0 - l0) / l0
summary.append(f"p=0: {len(rr)} intervals, r in [{rr.min():.3g},{rr.max():.3g}], g in [{l0.min():.7f},{h0.max():.7f}], "
               f"median rel. width {np.median(rel):.2e}, max rel. width {rel.max():.2e}")
write("cert_p0.dat", *thin(rr, l0, h0))

# Figure 2(a): g_lim(theta, k) from limit_table.txt
rows = [l.split() for l in open(os.path.join(PROJ, "code", "limit_table.txt")) if l[:1] == " "]
with open(os.path.join(OUT, "glim.dat"), "w") as f:
    f.write("theta k0 k1 k2 k5 k10 k20\n")
    for r in rows: f.write(" ".join(r) + "\n")
# Figure 2(b): stored equilibria against the corrected limit, from limit_vs_equilibria.txt
rows = [l.split() for l in open(os.path.join(PROJ, "code", "limit_vs_equilibria.txt"))][1:]
E = np.array([[float(x) for x in r[:8]] for r in rows if len(r) >= 8])
with open(os.path.join(OUT, "eqlim.dat"), "w") as f:
    f.write("k theta p kap geq glim gcorr ratio\n")
    for e in E: f.write(" ".join(f"{x:g}" for x in e) + "\n")
summary.append(f"limit_vs_equilibria: {len(E)} equilibria, ratio g_eq/(g_lim+lnl*kap*M) in [{E[:,7].min():.3f},{E[:,7].max():.3f}]")
open(os.path.join(HERE, "make_figures.out"), "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
