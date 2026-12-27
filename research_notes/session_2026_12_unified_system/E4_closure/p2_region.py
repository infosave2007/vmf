"""Region of items (1)-(9): alpha edges on the grid of m. Uses the functions of block D4 (edges confirmed by its checker); asymmetry of the relic neutrinos: lower edges of verify_D4 v3b_edge.json, interpolated in ln m between 2, 60, 1988 GeV, constant beyond."""
import os, sys, json, math
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); D4 = os.path.join(HERE, "..", "D4_joint_derived"); sys.path.insert(0, D4)
OUT = HERE
from h1_region import *
import numpy as np
nd = Need("all"); ms = np.geomspace(1.7, 6500, 30); out = []
E = json.load(open(os.path.join(OUT, "..", "verify_D4_joint_derived", "v3b_edge.json"))); tab = {}
for r in E:
    for k in ("eta=0.3", "eta=1"): tab.setdefault(k, {}).setdefault(round(r["m_GeV"], 2), []).append(r[k])
low = lambda k, m: float(np.exp(np.interp(math.log(m), np.log(sorted(tab[k])), [np.mean(np.log(tab[k][q])) for q in sorted(tab[k])])))
for m in ms:
    r = alpha_range(m/UNIT, nd); o = dict(m_GeV=float(m), alpha=r[:2] if r else None, connected=r[2] if r else None, low_eta03=low("eta=0.3", m), low_eta1=low("eta=1", m), bbn=4.77e-23/m, loop=1.9e-20*m/2); out.append(o); print({k: v if not isinstance(v, float) else float("%.3g" % v) for k, v in o.items()}, flush=True)
json.dump(dict(m_top_GeV=m_pen(nd)*UNIT, rows=out), open(os.path.join(OUT, "p2_region.json"), "w"), indent=0)
print(m_pen(nd)*UNIT)
