import json, math
from v6_two_fluid import vis, solve_star, star
from v_tov import DarkEOS
out = {}
s = solve_star(None, 0.77, 0.0); out["GD3000_f0_M0.77"] = dict(R_vis=s["radii"][0]); print(out, flush=True)
d = DarkEOS(3000.0)
s = solve_star(d, 0.77, 0.05, guess=[s["u"][0], None]); out["GD3000_f5_M0.77"] = dict(R_vis=s["radii"][0], R_dark=s["radii"][1], ok=s["ok"]); print(out, flush=True)
d0 = DarkEOS(0.0)
s0 = solve_star(None, 0.77, 0.0)
s = solve_star(d0, 0.77, 0.20, guess=[s0["u"][0] + 0.8, None]); out["GD0_f20_M0.77"] = dict(R_vis=s["radii"][0], R_dark=s["radii"][1], ok=s["ok"], M=s["M"], f=s["masses"][1]/s["M"]); print(out, flush=True)
# single-fluid M_max of the visible EOS
import numpy as np
from scipy.optimize import minimize_scalar
r = minimize_scalar(lambda lp: -star([vis],[math.exp(lp)], rtol=1e-9)["M"], bounds=(math.log(200), math.log(690)), method="bounded", options={"xatol":1e-5})
out["Mmax_vis"] = -r.fun; sm = star([vis],[math.exp(r.x)], rtol=1e-9)
s14 = solve_star(None, 1.4, 0.0); out["vis_1.4"] = dict(R=s14["radii"][0], Lambda=s14["Lambda"])
print(out, flush=True)
json.dump(out, open("v13_hess.json","w"), indent=1, default=float)
