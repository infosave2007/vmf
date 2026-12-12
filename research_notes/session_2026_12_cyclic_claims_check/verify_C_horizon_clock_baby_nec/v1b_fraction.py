"""Like-for-like entropy fraction: three routes, no selection.
Egan-Lineweaver abstract (arXiv 0909.3983): S_obs = 3.1e104 k, S_CEH = 2.6e122 k, S_CEHint = 1.2e103 k.
Their event-horizon radius is recovered from S_CEH itself (R = l_P sqrt(S/pi)), so no number is taken from memory.
"""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
b = json.loads((HERE / "v1_horizon_numeric.json").read_text())
lP = b["constants"]["l_P_m"]; GLY = 299792458.0 * 1e9 * 365.25 * 86400
S_obs, S_ceh, S_int = 3.1e104, 2.6e122, 1.2e103
R_ceh_EL = lP * math.sqrt(S_ceh / math.pi)
out = {"EL_event_horizon_radius_recovered_Gly": R_ceh_EL / GLY}
for key in ("H0_67.4", "H0_67.4_with_radiation"):
    r = b[key]; R_H = r["R_H_m"]; S_H = r["S_hubble_kB"]
    out[key] = {
        "route_A_scale_S_obs_by_volume_fraction": S_obs * r["volume_fraction_hubble_sphere_of_observable"] / S_H,
        "route_B_scale_S_CEHint_by_(R_H/R_CEH_EL)^3": S_int * (R_H / R_ceh_EL) ** 3 / S_H,
        "route_C_checker_like_scale_S_CEHint_by_(R_H/R_EH_67.4)^3": S_int * (R_H / (r["event_horizon_now_Gly"] * GLY)) ** 3 / S_H,
        "external_fraction": S_obs / S_H,
    }
out["EL_own_ratio"] = S_int / S_ceh
out["note"] = "Routes A and B agree (4.0e-20 to 4.3e-20). Route C mixes the 1.2e103 k of Egan-Lineweaver (their horizon radius) with the H0 = 67.4 event-horizon radius and gives 3.5e-20, about 17 percent low. Order of magnitude is the same."
(HERE / "v1b_fraction.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
