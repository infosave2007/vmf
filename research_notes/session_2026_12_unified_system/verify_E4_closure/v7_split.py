"""Which channel carries the median excess of the builder: isolated or merged. His functions of p5_stars at the points of his map that are not violated (every 6th), and his own file p5_stars.json."""
import sys, os, json, math, numpy as np
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..", "E4_closure"); sys.path.insert(0, B)
from p5_stars import Halo, iso, excess, merged, lim, mg, MUC, T_dec
import multiprocessing as mp
d = json.load(open(os.path.join(B, "p6_map.json"))); P = [dict(zip(d["columns"], p)) for p in d["points"]]; Q = [(np.geomspace(1.7, 6500, 30)[p["i"]], p["alpha"], p["star_central"]) for p in P if p["status"] == "UNDECIDED"][::6]
def f(q):
    m, a, c = q; h = Halo(m); T = T_dec(m, a); L = float(lim(mg(MUC, m), T, False)[0]); e = [excess(iso(h, m, a, cap=True, q=.3, b=b)[1], m, T, False, False) for b in (.03, .7)]; return [e[0], e[1], merged(h, m, a)[0]/L, merged(h, m, a, seeds=True)[0]/L, c, m, a]
if __name__ == "__main__":
    with mp.get_context("fork").Pool(2) as p: R = np.array(p.map(f, Q, chunksize=4))
    o = dict(points=len(R)); mrg = np.maximum(R[:, 2], R[:, 3])
    for k, z in {"isolated, b=0.03": R[:, 0], "isolated, b=0.7": R[:, 1], "merged, slow star growth": R[:, 2], "merged, seeds at birth": R[:, 3], "merged, larger of the two": mrg, "all channels, as on his map": R[:, 4], "largest of the columns, check": R[:, :4].max(1)}.items(): o[k] = dict(median=float(np.median(z)), above_1=int((z > 1).sum()), above_1e5=int((z > 1e5).sum())); print(k, o[k])
    o["isolated larger than merged"] = int((R[:, 0] > mrg).sum()); print(o["isolated larger than merged"], "of", len(R)); json.dump(o, open(os.path.join(HERE, "v7_split.json"), "w"), indent=0)
