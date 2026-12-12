# validation of the verifier's TOV/tidal/rotation code on cases with known answers
import math, json, numpy as np
from v_tov import TabEOS, star, KAPPA, MSUN_KM
out = {}
# (1) n=1 polytrope P = K eps^2 (energy-density polytrope), Newtonian limit: y(R) -> (pi^2-9)/3 = 0.289868, k2 -> 0.25991
class Poly:
    def __init__(s, K): s.K = K
    def eps(s, P): return math.sqrt(P / s.K) if P > 0 else 0.0
    def dedp(s, P): return 0.5 / math.sqrt(P * s.K)
p = Poly(8.43e-5)
r = star([p], [3e-7], pstop=1e-19, rtol=1e-11)
out["n1_polytrope_newtonian"] = dict(C=r["C"], yR=r["yR"], k2=r["k2"], yR_exact=(math.pi**2-9)/3, k2_exact=0.259909)
print(out["n1_polytrope_newtonian"])
# (2) Newtonian uniform-ish check of the moment of inertia: n=1 polytrope I/(M R^2) -> 0.26138
out["n1_polytrope_I_over_MR2"] = dict(val=r["I_km3"]/(r["M_km"]*r["R_out"]**2), exact=0.261380)
print(out["n1_polytrope_I_over_MR2"])
# (3) relativistic incompressible star C=0.2: known k2 ~ ? skipped (surface density jump needs a junction term)
# (4) vacuum-extension invariance is tested in the two-fluid script
json.dump(out, open("v4_validate_tov.json", "w"), indent=1)
