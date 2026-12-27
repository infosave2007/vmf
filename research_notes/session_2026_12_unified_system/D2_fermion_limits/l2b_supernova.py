"""Supernova region and laboratory edge of arXiv:2311.00033 fig. 10 (a: mu, b: tau), read from the raster in the pdf by colour. Mass 0.1 to 1 GeV. Added after the first map was seen: the declaration did not mention supernovae."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = os.environ["WORK"]; HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "l2_limits.json"))); MG = np.array(D["M_GeV"])
SN = [(0, 91, 0), (0, 170, 0), (0, 72, 139), (0, 53, 102)]; LAB = [(0, 0, 0), (0, 91, 0), (0, 53, 102)]
def member(col, S): return np.any([np.abs(col-np.array(s)).sum(1) < 25 for s in S], axis=0)
def runs(b, n=9):
    d = np.flatnonzero(np.diff(np.concatenate([[0], b.astype(int), [0]]))); return [(i, j) for i, j in zip(d[::2], d[1::2]) if j-i >= n]
def fill(b, gap=8):
    r = runs(b, 4); o = np.zeros_like(b)
    for i, j in r: o[i:j] = True
    for (i, j), (k, l) in zip(r[:-1], r[1:]):
        if k-j <= gap: o[j:k] = True
    return o
out = {}
for f, n in (("mu", "a"), ("tau", "b")):
    a = (plt.imread(os.path.join(W, f"ims{n}-000.png"))[..., :3]*255).astype(int); R = dict(sn_top=[], sn_bottom=[], lab=[])
    for m in MG:
        if not .1 <= m <= .99: [R[k].append(None) for k in R]; continue
        x = int(round(445+1297*(np.log10(m)+2))); T, B, Lb = [], [], []
        for c in range(x-6, x+7, 3):
            col = a[70:1660, c]; u = lambda i: 10**(-(i+70-63)/109.15); s = runs(fill(member(col, SN)), 9); l = runs(fill(member(col, LAB)), 9)
            if s: T.append(u(s[0][0])); q = [r for r in s if u(r[0]) > 3e-11]; B.append(u(q[-1][1]) if q else np.nan)
            if l: q = [r for r in l if u(r[0]) > 1e-9]; Lb.append(min(u(r[1]) for r in q))
        R["sn_top"].append(max(T) if T else None); R["sn_bottom"].append(float(np.nanmin(B)) if B and np.isfinite(B).any() else None); R["lab"].append(min(Lb) if Lb else None)
    out[f] = R; e = [m for m, t in zip(MG, R["sn_top"]) if t and m < .8]; print(f, "SN region ends at M =", max(e))
    for m in (.15, .2, .25, .3, .35, .4, .45, .5, .53, .56, .58, .6, .62, .65, .7, .9): i = int(np.argmin(abs(np.log(MG/m)))); print("  %.3f" % MG[i], {k: v[i] and "%.2g" % v[i] for k, v in R.items()}, "compilation", D[f]["limit"][i])
json.dump(dict(M_GeV=MG.tolist(), **out), open(os.path.join(HERE, "l2b_supernova.json"), "w"), indent=0)
