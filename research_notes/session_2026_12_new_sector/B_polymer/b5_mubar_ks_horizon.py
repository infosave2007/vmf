#!/usr/bin/env python3
"""B5: why the Boehmer-Vandersloot-type mu-bar Kantowski-Sachs scheme (db = ell/R, dc = ell R/|pb|)
cannot be the BH sector with a km-scale ell.

In physical terms the mu-bar KS scheme polymerises ell*H_R and ell*H_A (directional Hubble rates
of the interior slicing). Classically, on the KS slicing of Schwarzschild,
    H_A = M/(T^2 sqrt(2M/T - 1))  -> infinity at the horizon T -> 2M   (slicing, not curvature),
so ell*H_A >= 1 in a layer at every horizon, for every mass, at arbitrarily low curvature.
Equivalent exterior statement: static-observer acceleration a = M/(r^2 sqrt(1-2M/r)) is bounded by
~1/ell in a polymerised static region; Rindler: a = 1/rho_proper, so the modified layer has proper
thickness ~ ell = 2.2 km around every horizon. We compute the layer for representative masses and
the ratio of curvature there to the bounce curvature.
"""
import json, math
from pathlib import Path
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
rows = []
for Ms in (3.0, 10.0, 62.0, 4.3e6, 6.5e9):
    M = Ms * GM_SUN_KM / ELL_KM
    # interior: ell*H_A = 1 at T_*:
    # u = 2M/T - 1 in (0, 1]: ell*H_A = (1+u)^2 / (4 M sqrt(u))
    g = lambda u: (1 + u) ** 2 / (4 * M * math.sqrt(u)) - 1.0
    u_star = math.exp(brentq(lambda lu: g(math.exp(lu)), -690.0, 0.0, xtol=1e-12)) if g(1.0) < 0 else 1.0
    T_star = 2 * M / (1 + u_star)
    K_star = 48 * M * M / T_star**6
    rows.append({"M_Msun": Ms, "M_ell": M, "T_star_over_2M": T_star / (2 * M),
                 "one_minus_T_star_over_2M": u_star / (1 + u_star),
                 "Kretschmann_there_ell_m4": K_star,
                 "K_there_over_K_qOS_bound_360": K_star / 360.0,
                 "coord_layer_km": 2 * M * u_star / (1 + u_star) * ELL_KM,
                 "proper_layer_km_rindler": ELL_KM})
out = {"rows": rows,
       "conclusion": "mu-bar KS (BV) changes O(1) physics at every horizon at curvature ~ 3/(4 M^4) (Schwarzschild horizon value), "
                     "i.e. far below 1/ell^4 for M >> ell: quantum effects at low curvature (Corichi-Singh 2016 critique); "
                     "with ell = 2.2 km this touches the near-horizon zone of every astrophysical BH. Not a viable BH sector."}
(HERE / "b5_mubar_ks_horizon_results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
