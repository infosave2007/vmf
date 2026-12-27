"""Own reading of the figures: laboratory limits (arXiv:2304.06772 fig. 1, rendered from the pdf) and supernova region (arXiv:2311.00033 fig. 10), masses 0.40 to 1.5 GeV. Method: named region colours, longest contiguous run of a colour family in one pixel column. Folder with the rendered pictures in the variable WORK."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = os.environ["WORK"]; HERE = os.path.dirname(os.path.abspath(__file__)); B = "/home/user/vmf/research_notes/session_2026_12_unified_system/D2_fermion_limits/"
rd = lambda f: (plt.imread(os.path.join(W, f))[..., :3]*255).astype(int)
def runs(b, n):
    d = np.flatnonzero(np.diff(np.concatenate([[0], b.astype(int), [0]]))); return [(i, j) for i, j in zip(d[::2], d[1::2]) if j-i >= n]
AX = {"e": ("ue-1.png", 251.5, 2682.5, 46.5, 958.5, -2.), "mu": ("um-1.png", 254.5, 2685.5, 46.5, 958.5, -2.), "tau": ("ut-1.png", 251.5, 2682.5, 29, 941.5, np.log10(.4))}
def lab(f, m):
    fn, x0, x1, y0, y1, top = AX[f]; a = rd(fn); x = int(round(x0+(x1-x0)*(np.log10(m)+3)/5)); c = a[int(y0)+4:int(y1)-4, x]
    fam = (c.max(1)-c.min(1) > 40) & (c.sum(1) < 640); r = runs(fam, 12); y = r[-1][1]+int(y0)+4; return 10**(top+(-10-top)*(y-y0)/(y1-y0))
def sn(q, m):
    """pure green of the supernova region, alone or over the blue and grey regions: upper and lower edge of the upper region"""
    a = rd(f"f10{q}-1.png"); x = int(round(445+(3040-445)*(np.log10(m*1e3)-1)/2)); c = a[70:1660, x]; g = (c[:, 1]-c[:, 0] > 12) & (c[:, 1] > 100); r = runs(g, 25); u = lambda y: 10**(-14.68*(y+70-63.5)/(1667-63.5)) if False else None
    return [(i+70, j+70) for i, j in r]
if __name__ == "__main__":
    a = rd("f10b-1.png"); col = a[70:1660, 3033]; dark = np.flatnonzero(col.sum(1) < 200)+70; g = np.split(dark, np.flatnonzero(np.diff(dark) > 3)+1); print("ticks y", [round(float(np.mean(z)), 1) for z in g])
    D = json.load(open(B+"l2_limits.json")); MG = np.array(D["M_GeV"]); S = json.load(open(B+"l2b_supernova.json")); o = {"lab": {}, "sn_pixels": {}}
    for f in AX:
        o["lab"][f] = {str(m): dict(own=lab(f, m), builder=float(np.exp(np.interp(np.log(m), np.log(MG), np.log([x or 1e-2 for x in D[f]["limit"]]))))) for m in (.42, .45, .47, .5, .55, .6, .65, .7, .8, .9, 1., 1.2, 1.5)}
        print(f, {k: ("%.2e %.2e" % (v["own"], v["builder"])) for k, v in o["lab"][f].items()})
    for q in "ab":
        for m in (.42, .45, .47, .5, .52, .55, .57, .58, .59, .6, .61, .62, .63): print(q, m, sn(q, m))
    json.dump(o, open(os.path.join(HERE, "v2_read.json"), "w"), indent=0)
