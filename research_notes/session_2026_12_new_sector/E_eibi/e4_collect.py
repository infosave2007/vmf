#!/usr/bin/env python3
"""Collect E_eibi key numbers and verdicts into summary.json (reads e1/e2/e3 json only)."""
import json
from pathlib import Path
H = Path(__file__).parent
e1 = json.loads((H / "e1_cosmology.json").read_text())
e2 = json.loads((H / "e2_neutron_stars.json").read_text())
e3 = json.loads((H / "e3_collapse_stability.json").read_text())
ns = {}
for m in ("TW99", "Bridge8", "Bridge8_Soft"):
    ns[m] = {}
    for k in ("GR", "GR_via_map_rho_c_1e30", "EiBI_kappa_neg", "EiBI_kappa_pos_info_only"):
        r = e2[m][k]
        ns[m][k] = {q: r.get(q) for q in ("M_max", "R_1p4", "R_2p0", "Lambda_1p4", "chi2", "p_chi2_nu8", "max_abs_z_PIT", "passes_S",
                                          "z_PIT", "flags", "no_J0614", "static_chi2")}
        if "hydrostatic_check_Mmax" in r:
            ns[m][k]["hydrostatic_residual_EiBI"] = r["hydrostatic_check_Mmax"]["max_abs_rel_residual"]
            ns[m][k]["hydrostatic_residual_if_GR_potential"] = max(abs(v) for v in r["hydrostatic_check_Mmax"]["same_with_Phi_q_only_rel"])
            ns[m][k]["centre_x_Mmax"] = r["centre_Mmax"]["x=eps/rho_c"]
            ns[m][k]["cq2_min_max_branch"] = r["cq2_range_stellar_branch"]
summary = {
    "kappa": {"sign": -1, "kappa_geom_km2": e1["units"]["kappa_geom_km2"], "kappa_A_m5kg-1s-2": e3["kappa_A_m5_kg-1_s-2"],
              "conventions_coincide": "bounce at 1 + 8 pi G kappa rho = 0 for every w >= 0, so 8 pi G |kappa| rho_c = 1 <=> rho_bounce = rho_c"},
    "C1": {"verdict": "PASS (physical metric); caveat: q degenerate at the bounce", "rho_bounce_over_rho_c": 1.0,
           "Hdot_B_c2_over_ell2": 4.0, "K_bounce_ell-4": e1["bounce"]["radiation"]["Kretschmann_ell4"],
           "T_max_MeV": e1["T_max_MeV"], "kappa_pos": "loitering (radiation, H^2 ~ (3 - x)^2) / no bounce (dust, H^2 -> 8/3k)",
           "t_x0.05_to_bounce_s": {w: e1["bounce"][w]["t_x0.05_to_bounce_s"] for w in e1["bounce"]}},
    "C2": {"verdict": "FAIL", "junction": e3["junction_sharp_edge"], "dust_cq2_over_x": -0.25, "edge_particle": e3["edge_particle"]},
    "C3": {"verdict": "PASS (vacuum = GR exactly); literature nuclear bound ambiguous (open)", "Sun": e3["Sun"], "WD": e3["WD_centre_1e10kgm3"],
           "Avelino_selfgravity": e3["Avelino_selfgravity_kappa_lt_GR2_R10km"]},
    "C4": {"verdict": "FAIL", "cq2_zero_radiation_x": e1["bounce"]["radiation"]["cq2_zero_x"], "cq2_zero_stiff_x": e1["bounce"]["stiff"]["cq2_zero_x"],
           "dust_cq2_over_x": e1["bounce"]["dust"]["cq2_small_x_over_x"], "tensor_h_vs_eps_radiation_k0.1": e1["tensor_modes_radiation"]["0.1"],
           "surface_singularity": {k: {q: v[q] for q in v if q != "table"} for k, v in e3["surface_singularity"].items()}},
    "C5": {"verdict": "PASS", **e1["C5"]},
    "C6": {"verdict": "PASS", **e1["BBN"]},
    "C7": {"verdict": "PASS"},
    "C8": {"verdict": "FAIL", "models": ns},
}
(H / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
print("ok")
