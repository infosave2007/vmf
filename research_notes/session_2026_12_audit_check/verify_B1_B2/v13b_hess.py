import json, math
from scipy.optimize import brentq, root, minimize_scalar
from v6_two_fluid import vis, solve_star, star
from v_tov import DarkEOS
out = {}
d0 = DarkEOS(0.0)
def fr(lpv, lpd): return star([vis, d0], [math.exp(lpv), math.exp(lpd)], rtol=1e-9)
# G_D = 0, f = 20 %, M = 0.77: nested solve (dark core is compact, so central dark pressure is large)
def f_of(lpv, lpd):
    s = fr(lpv, lpd); return s["masses"][1]/s["M"]
def lpd_for(lpv): return brentq(lambda lpd: f_of(lpv, lpd) - 0.20, math.log(1.0), math.log(3000.0), xtol=1e-6)
def M_of(lpv): return fr(lpv, lpd_for(lpv))["M"]
for lpv in (math.log(20), math.log(40), math.log(80), math.log(160)):
    print("pcv", math.exp(lpv), "M", M_of(lpv), flush=True)
lpv = brentq(lambda l: M_of(l) - 0.77, math.log(15), math.log(160), xtol=1e-6)
s = fr(lpv, lpd_for(lpv)); out["GD0_f20_M0.77"] = dict(M=s["M"], f=s["masses"][1]/s["M"], R_vis=s["radii"][0], R_dark=s["radii"][1])
print(out, flush=True)
r = minimize_scalar(lambda l: -M_of(l), bounds=(math.log(150), math.log(680)), method="bounded", options={"xatol": 1e-3})
out["GD0_f20_Mmax"] = -r.fun; print(out, flush=True)
r = minimize_scalar(lambda lp: -star([vis],[math.exp(lp)], rtol=1e-9)["M"], bounds=(math.log(200), math.log(690)), method="bounded", options={"xatol":1e-5})
out["Mmax_vis"] = -r.fun
s14 = solve_star(None, 1.4, 0.0); out["vis_1.4"] = dict(R=s14["radii"][0], Lambda=s14["Lambda"])
print(out, flush=True)
json.dump(out, open("v13b_hess.json","w"), indent=1, default=float)
