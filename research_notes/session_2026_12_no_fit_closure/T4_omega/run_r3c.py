#!/usr/bin/env python3
"""T4 sensitivity: R3 + W-dependence of the nucleon Dirac sea in Chin's RHA subtraction (NOT derivable from the action;
does not count for PASS). Thermodynamically consistent: Delta E = V_Chin(M y - Phi) - V_Chin(M - Phi) enters eps, P and both field equations."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t4_core as T
import run_t4 as RT

t0 = time.time()
m = T.TW99W("R3C")
host = T.TW99W("host")
n0h = host.saturation()["n0"]
out = {"mode": "R3C (sensitivity, not derivable)", "thermo_check_max_rel": {"snm": T.thermo_check(m, n0=n0h), "delta0.6": T.thermo_check(m, n0=n0h, delta=0.6)},
       "dip_snm": T.dip_curve(m, RT.XS, n0h)}
out["dip_criterion"] = RT.dip_pass(out["dip_snm"])
out["beta_pressure_vs_host"] = {str(x): 100 * (RT.pbeta(m, x * n0h) / RT.pbeta(host, x * n0h) - 1) for x in (1.5, 2.0, 3.0, 4.0)}
out["joint"], _ = RT.eval_host_like(m, "R3C", n0h)
out["wall_s"] = time.time() - t0
(HERE / "t4_results_r3c.json").write_text(json.dumps(out, indent=1, default=str))
print({k: out[k] for k in ("thermo_check_max_rel", "dip_criterion", "beta_pressure_vs_host")})
print({k: out["joint"][k] for k in ("M_max", "R_eq_144", "chi2", "p_chi2_nu", "max_abs_z_PIT", "passes_S", "split_16O_1p", "passes_O")})
print(out["joint"]["saturation"], out["joint"]["ground_state"])
