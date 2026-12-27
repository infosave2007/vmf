"""V7. The late energy map of the builder (g2_late_map.py) uses (y delta/m)^2=8 pi alpha/beta*356 (H M_Pl/m)^2 for a halo of 178 mean densities. With rho=178*3 H^2 M_Pl^2 and rho=m^2 delta^2/2 the number is 1068. His own halo table (g3_heavy.json, column y_delta_over_m) agrees with 1068. Here his function is run with the right number and his region finder is fed with the new table; nothing of his is written over."""
import sys, os, json
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); D4 = os.path.join(os.path.dirname(HERE), "D4_joint_derived"); sys.path.insert(0, D4); os.chdir(HERE)
import math, numpy as np
import h1_region as R, g2_late_map as G
src = open(os.path.join(D4, "g2_late_map.py")).read(); assert src.count("*356)") == 2
G3 = json.load(open(os.path.join(D4, "g3_heavy.json")))["points"]; test = [dict(m_GeV=p["m_GeV"], alpha=p["alpha"], table=p["generations"][0]["y_delta_over_m"], with_1068=math.sqrt(8*math.pi*p["alpha"]/math.sqrt(.75)*1068)*p["generations"][0]["H_over_m"]*2.435e18/p["m_GeV"], with_356=math.sqrt(8*math.pi*p["alpha"]/math.sqrt(.75)*356)*p["generations"][0]["H_over_m"]*2.435e18/p["m_GeV"]) for p in G3]; [print(t) for t in test]
def body(k): ns = dict(G.__dict__); s = src[src.index("fast = lambda"):src.index("def star(")].replace("*356)", "*%d)" % k); exec(s, ns); return ns["late"], ns["worst"]
from multiprocessing import Pool
ms = np.geomspace(1.2, 7000, 34); cs = np.geomspace(1e-6, .03, 40); MP = 2.435e18
def row(a):
    k, m = a; L, W = body(k); return [(L(m, c*m/MP), W(m, c*m/MP)) if c*m/MP*m > 4.6e-23 else None for c in cs]
if __name__ == "__main__":
    from h1_region import *
    HERE = os.path.dirname(os.path.abspath(__file__))          # the star import carries another HERE
    nd = Need("all"); top = m_pen(nd); out = dict(test=test)
    for k in (356, 1068):
        with Pool(2) as p: T = p.map(row, [(k, m) for m in ms])
        F = np.array([[[max(x, 1e-9) for x in c[0][0]] if c else [1e6]*7 for c in r] for r in T]); w = np.array([[max(c[1], 1e-9) if c else 1e9 for c in r] for r in T]); R.FAST = RegularGridInterpolator((np.log(ms), np.log(cs), np.log(np.array(G.GAM))), np.log(F), bounds_error=False, fill_value=None); R.WORST = RegularGridInterpolator((np.log(ms), np.log(cs)), np.log(w), bounds_error=False, fill_value=None)
        for name in ("late", "clean"):
            m, A, g = R.grid(nd, {**OPT, "clump": name}); r = rect(m, A, g, top); out["%s with %d" % (name, k)] = {x: r.get(x) for x in ("square", "m_GeV", "alpha", "decades")}; print(name, k, out["%s with %d" % (name, k)], flush=True)
    json.dump(out, open(os.path.join(HERE, "v7_late.json"), "w"), indent=0, default=float)
