"""After r6 (added after seeing it): deep start (180) for shallow and deep wells, depths above 0.75, and why a narrow well does not close the cycle:
the dark energy part has a minimum in phi; phi is trapped if the trough does not overtake it before that."""
import json, math
import numpy as np
from scipy.optimize import brentq
import r1_quanta as r1
from r2_region import Model, Fast, region, HERE
out = {}
dg = lambda p: sum(c * math.cos(n * math.pi * p / 20) for n, c in ((1, 1), (2, .9), (3, .54), (4, .2)))
P = np.linspace(20, 40, 4001)
out["zeros_of_plateau_slope"] = [float(brentq(dg, a, b)) for a, b in zip(P, P[1:]) if dg(a) * dg(b) < 0]
out["phi_where_trough_reaches_1e-111"] = {str(a): 40 - 40 / math.pi * math.asin(math.sqrt(math.log(0.25e111) / a)) for a in (400, 1100, 1500, 2200, 4400)}
print(out, flush=True)
E = np.arange(-24, 15) / 12
out["rows"] = []
for Ve in (0.03, 0.1, 0.75, 0.9, 1.2):
    w = r1.Well(1100.0, Ve)
    d = 180.0 if Ve < 0.2 else 100.0
    c = {"phi": r1.charge(w, "pair", E, depth=d)[0], "chi": 0.0242 if Ve == 0.03 else 0.0254 if Ve == 0.1 else 0.1 * Ve / 0.7, "grav": 0.027 if Ve < 0.2 else 0.045}
    M = Model(1100.0, Ve, C=c)
    M.table(-28.0, -25.5, 5)
    g = region(Fast(M))
    out["rows"].append({"V_ek": Ve, "charge_phi": c["phi"], "chi_and_gravitons_put_by_hand": True, **{k: g[k] for k in ("s", "E_b", "c_r")}})
    print(out["rows"][-1], flush=True)
    (HERE / "r8_shape_more.json").write_text(json.dumps(out, indent=1, default=float))
