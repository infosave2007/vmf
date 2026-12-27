"""Laboratory upper limits on U^2(M_N), one flavour at a time, digitised from figures of arXiv papers.
Base: compilation arXiv:2304.06772 fig. 1 (raster inside the pdf, shaded regions). Newer LHC results: vector curves, Dirac panels where they exist.
Only the lower branch of displaced searches is used; everything above it is treated as excluded (stricter than the papers).
Needs the untracked folder lit/ (papers) and a work folder in the variable WORK with svg files made by pdftocairo and png made by pdfimages."""
import os, sys, re, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WORK", "")
def svg_paths(fn):
    out = []
    for m in re.finditer(r"<path ([^>]*?)/>", open(fn).read(), re.S):
        a = m.group(1); d = re.search(r'(?<![a-z])d="([^"]*)"', a); t = re.search(r'transform="matrix\(([^)]*)\)"', a); M = [float(x) for x in t.group(1).split(",")] if t else [1, 0, 0, 1, 0, 0]
        P, c, b = [], None, []
        for x in re.findall(r"[MLCZHV]|-?[\d.]+(?:e-?\d+)?", d.group(1) if d else ""):
            if x.isalpha(): c, b = x, []; continue
            b.append(float(x))
            if len(b) == {"C": 6}.get(c, 2): X, Y = b[-2:]; P.append((M[0]*X+M[2]*Y+M[4], M[1]*X+M[3]*Y+M[5])); b = []
        out.append(np.array(P))
    return out
def raster(f):
    """lowest edge of a filled region in every pixel column"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    a = (plt.imread(os.path.join(W, f"im_{f}-000.png"))[..., :3]*255).astype(int); x0, x1, y0, y1, top = {"e": (370, 4421, 38, 1558, -2.), "mu": (378, 4429, 38, 1558, -2.), "tau": (370, 4421, 2, 1522, math.log10(.4))}[f]
    out = []; run = 40
    for c in range(x0+8, x1-8, 3):
        col = a[y0+8:y1-8, c]; colour = (col.max(1)-col.min(1) > 18) | (col.max(1) < 150); same = np.abs(np.diff(col, axis=0)).sum(1) < 25; good = colour[1:] & same; n = 0; y = None
        for i in range(len(good)-1, -1, -1):
            n = n+1 if good[i] else 0
            if n == run: y = i+run; break
        out.append((10**(-3+5*(c-x0)/(x1-x0)), 10**(-10+(top+10)*(y1-(y+y0+8))/(y1-y0)) if y is not None else np.nan))
    return np.array(out)
# name: (svg, path number, x(m) as (pixel, mass, pixels per GeV) or log, y as (pixel, log10, pixels per decade))
CURVES = {"e": [("CMS displaced lepton+vertex, Dirac, 2407.10717 fig 13", "c13e", 275, ("lin", 80.4, 1., 25.08), (41.2, -2, 77.57)), ("ATLAS displaced, Dirac, 2503.16213 fig 6a", "a6e", 275, ("lin", 90.7, 0., 23.57), (23.4, -2, 45.45)),
                ("CMS prompt, Dirac, 2403.00100 fig 12", "p12e", 324, ("log", 81.3, 1., 201.4), None)],
          "mu": [("CMS displaced lepton+vertex, Dirac, 2407.10717 fig 13", "c13m", 275, ("lin", 83.3, 1., 24.92), (41.2, -2, 77.57)), ("ATLAS displaced, Dirac, 2503.16213 fig 6b", "a6m", 276, ("lin", 90.7, 0., 23.57), (23.4, -2, 45.45)),
                 ("CMS B parking, Dirac, 2403.04584 fig 10", "b10m", 122, ("lin", 108., 1., 334.8), (672.8, -7, 116.42)), ("CMS prompt muon+displaced dimuon, Majorana, 2610.40911 fig 8", "q8m", 218, ("lin", 90., 1., 136.1), (163.9, -2, 110.87))], "tau": []}
TEXT = {"e": [("CMS muon system, Dirac, 2402.18658 table 5", 2.8, 8.9e-6), ("ATLAS prompt, 2508.20929 abstract (15 to 30 GeV)", (15., 30.), 1.1e-5)],
        "mu": [("CMS muon system, Dirac, 2402.18658 table 5", 3.3, 4.6e-6), ("ATLAS prompt, 2508.20929 abstract (15 to 30 GeV)", (15., 30.), 5e-6)], "tau": [("CMS muon system, Dirac, 2402.18658 table 5", 1.8, 3.1e-4)]}
MG = np.geomspace(.1, 90, 200)
def curve(q):
    lab, f, n, X, Y = q; P = svg_paths(os.path.join(W, f+".svg"))[n]
    if Y is None: return None
    m = (P[:, 0]-X[1])/X[3]+X[2]; u = 10**(Y[1]-(P[:, 1]-Y[0])/Y[2]); out = []
    for g in MG:   # lowest crossing at the mass g
        c = [u[i]*(u[i+1]/u[i])**((g-m[i])/(m[i+1]-m[i])) for i in range(len(m)-1) if min(m[i], m[i+1]) <= g < max(m[i], m[i+1])]; out.append(min(c) if c else np.nan)
    return np.array(out)
if __name__ == "__main__":
    out = {"M_GeV": MG.tolist(), "note": "nan replaced by null; above 80 GeV electroweak unitarity limits of the compilation"}; chk = {}
    for f in ("e", "mu", "tau"):
        r = raster(f); ok = np.isfinite(r[:, 1]); lm = np.log(r[ok, 0]); lu = np.log(r[ok, 1]); base = np.array([math.exp(np.min(lu[np.abs(lm-math.log(g)) < .5*math.log(MG[1]/MG[0])])) if np.any(np.abs(lm-math.log(g)) < .5*math.log(MG[1]/MG[0])) else np.nan for g in MG])
        best = base.copy(); src = np.array(["2304.06772 fig 1 (regions)"]*len(MG), dtype=object)
        for q in CURVES[f]:
            c = curve(q)
            if c is None: continue
            chk[f+" "+q[0]] = dict(min=float(np.nanmin(c)), at=float(MG[np.nanargmin(c)])); b = np.nan_to_num(c, nan=9.) < np.nan_to_num(best, nan=9.); best[b] = c[b]; src[b] = q[0]
        for lab, m, u in TEXT[f]:
            b = (np.abs(np.log(MG/m)) < .03 if not isinstance(m, tuple) else (MG >= m[0]) & (MG <= m[1])) & (np.nan_to_num(best, nan=9.) > u); best[b] = u; src[b] = lab
        out[f] = dict(limit=[None if not np.isfinite(x) else float("%.4g" % x) for x in best], source=src.tolist())
    out["check_minima"] = chk; json.dump(out, open(os.path.join(HERE, "l2_limits.json"), "w"), indent=0)
    print(json.dumps(chk, indent=1))
    for g in (.2, .3, .4, .5, .7, 1., 1.3, 1.6, 1.9, 2.2, 3, 4, 5, 7, 10, 13, 17, 25, 40, 60, 80):
        i = int(np.argmin(abs(np.log(MG/g)))); print("%6.2f" % MG[i], *["%s %s |" % (out[f]["limit"][i], out[f]["source"][i][:28]) for f in ("e", "mu", "tau")])
