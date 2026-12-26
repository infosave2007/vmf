"""Edges from the ten-fit table: Gamma=alpha m for the delta0=0.3 fits alone and septic switch-off for all; no new physics."""
from jlib import *
R = json.load(open(os.path.join(HERE, "j2_fits.json"))); S = json.load(open(os.path.join(HERE, "j5_edges.json")))["edges"]; out = {}
def best(am, cap, s=0):
    M = np.exp(np.linspace(math.log(1e-16), math.log(cap), 700)); ok = np.array([(math.log10(m), math.log10(strip(m)[s]), math.log10(min(strip(m)[2], am(m)))) for m in M]); ok = ok[ok[:, 2] > ok[:, 1]]
    if not len(ok): return None
    b = (0,); sq = 0.
    for i in range(0, len(ok), 5):
        for j in range(i, len(ok), 5):
            h = ok[i:j+1, 2].min()-ok[i:j+1, 1].max(); w = ok[j, 0]-ok[i, 0]; sq = max(sq, min(h, w))
            if h > 0 and w*h > b[0]: b = (w*h, w, h, 10**ok[i, 0], 10**ok[j, 0])
    return dict(m_min=10**ok[0, 0], m_max=10**ok[-1, 0], decades_alpha_max=float((ok[:, 2]-ok[:, 1]).max()), rectangle=b[1:], largest_square_decades=float(sq))
def amax(kind, sel, cut=1e9):
    x = sorted({r["m"] for r in R if r["m"] <= cut}); y = [min((r["alpha_max_item3"][kind] or 1e-60) for r in R if r["m"] == m and sel(r["fit"])) for m in x]; return (lambda m: math.exp(np.interp(math.log(m), np.log(x), np.log(y)))), dict(zip(map(str, x), y))
for lab, kind, sel in (("literal, delta0=0.3 fits only", "m+quintic", lambda f: f.endswith("d03")), ("septic, all fits", "m+septic", lambda f: True), ("fermion law tanh, septic, all", "fermi+septic", lambda f: True), ("fermion law tanh, quintic, all", "fermi+quintic", lambda f: True)):
    f, t = amax(kind, sel, 3.1e-13 if "quintic" in kind else 1e9); cap = 3.94e-13 if "quintic" not in kind or "0.3" in lab else 1.5e-13; out[lab] = dict(table=t, literal_5MeV=best(f, cap), strict_10MeV=best(f, cap, 1)); print(lab, slim(out[lab]))
save("j12_extra.json", slim(out))
