#!/usr/bin/env python3
"""Assemble result.json for direction 2 (dense_matter) from the partial_*.json files of this folder (no computation)."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def L(name):
    p = HERE / name
    return json.loads(p.read_text()) if p.exists() else None


def r(x, n=4):
    if x is None:
        return None
    if isinstance(x, (int,)) or x == 0:
        return x
    return float(f"{x:.{n}g}")


def main():
    dec = L("declared_before_compute.json")
    val = L("partial_validation.json")
    sc = L("partial_scans.json")
    tr = L("partial_transitions.json")
    b8 = L("partial_bridge8.json")
    bag = L("partial_bag.json")
    tov = L("partial_tov.json")
    rad = L("partial_radial.json")
    nco = L("partial_nc_quartic_order.json")
    ext = L("partial_extras.json")

    # ---------------- (a) action (Stueckelberg) summary
    act = {}
    for key, c in sc["configs"].items():
        g, pot, vec, matter = key.split("|")
        if vec != "stk":
            continue
        act[key] = {"n_star": None, "min_y_glob_over_0.05_to_1e4_n0": r(c["min_y_glob"], 5),
                    "y_glob_at_1e4_n0": r(c["y_glob_at_1e4n0"]), "first_n_over_n0_with_y_glob_gt_1": r(c["first_x_y_glob_gt_1"]),
                    "any_local_minimum_with_y_le_0.1": c["first_x_local_min_y_le_0.1"] is not None}
    nc = {}
    for key, t in tr.items():
        g, pot, vec, matter = key.split("|")
        if vec != "nc":
            continue
        e = {"n_star_fixed_n_over_n0": r(t.get("n_star_fixed_n_over_n0"), 5), "n_star_fm3": r(t.get("n_star_fixed_n_fm3"), 5)}
        if t.get("first_order"):
            e.update({"order": "first", "mu_t_MeV": r(t["mu_t_MeV"], 6), "p_t_MeV_fm3": r(t["p_t_MeV_fm3"], 5),
                      "n_normal_over_n0": r(t["n_normal_over_n0"], 5), "n_W0phase_over_n0": r(t["n_abnormal_over_n0"], 5),
                      "y_normal": r(t["y_normal"], 4), "y_W0phase": t["y_abnormal"],
                      "Delta_eps_latent_MeV_fm3": r(t["Delta_eps_latent_MeV_fm3"], 5), "Delta_eps_over_eps_normal": r(t["Delta_eps_over_eps_normal"], 4),
                      "T_Delta_s_per_baryon_MeV": 0.0, "per_baryon_heat_check_MeV": r(t["per_baryon_heat_check_MeV"], 2),
                      "grand_canonical_crosscheck_mu_rel": r(t.get("gc_vs_canonical_mu_rel"), 2)})
        else:
            e.update({"order": "continuous at this resolution; see nc_quartic_order (weakly first order, y jump ~ 2e-3)"})
        nc[key] = e

    # ---------------- Bridge8
    land = b8["landscape_snm"]
    b8sum = {}
    for key, rows in land.items():
        b8sum[key] = {"W_glob_over_W0_at_x": {str(rw["x"]): r(rw["W_glob_over_W0"], 4) for rw in rows},
                      "E_W0_minus_Emin_MeV_fm3_at_x": {str(rw["x"]): r(rw["E_W0_minus_Emin_MeV_fm3"], 4) for rw in rows},
                      "m2_W_at_W0eq0_MeV2_at_x": {str(rw["x"]): r(rw["m2_W_at_W0eq0_MeV2"], 4) for rw in rows},
                      "W0eq0_local_min_any_x": any(rw["W0eq0_is_local_min"] for rw in rows),
                      "W0eq0_global_any_x": any(rw["W_glob_over_W0"] < 0.1 for rw in rows)}
    b8beta = {k: [{"x": rw["x"], "eps_W0branch_minus_normal_MeV_fm3": r(rw.get("eps_W0_minus_normal_MeV_fm3"), 5),
                   "W_over_W0_normal": r(rw.get("W_over_W0_normal"), 5)} for rw in rows]
              for k, rows in b8["beta_normal_vs_W0_branch"].items()}

    # ---------------- bag EOS
    bagsum = {}
    for name, v in bag.items():
        bagsum[name] = {"B_quarter_MeV": r(v["B_quarter_MeV"], 6), "B_MeV_fm3": r(v["B_MeV_fm3"], 6), "4B_MeV_fm3": r(v["4B_MeV_fm3"], 6),
                        "4B_g_cm3": r(v["4B_g_cm3"], 4)}
        for kind in ("snm_massless", "beta_massless", "nc_vector_beta_orig_g10.12", "nc_vector_beta_bridge8_g12.2076"):
            zp = v[kind]["zero_pressure"]
            bagsum[name][kind] = {"eps_at_p0_MeV_fm3": r(zp.get("eps_p0_MeV_fm3"), 6), "n_at_p0_over_n0": r(zp.get("n_p0_over_n0"), 5),
                                  "E_per_A_at_p0_MeV": r(zp.get("E_per_A_p0_MeV"), 5),
                                  "absolutely_stable_vs_930MeV": zp.get("absolutely_stable_vs_930MeV"),
                                  "cs2_at_P_over_B_0.01_1_10": [r(c["cs2"], 4) for c in v[kind]["cs2"]]}
        bagsum[name]["bridge8_W0_functional_conformality_(eps-3p-4B)/eps"] = [r(x["trace_anomaly_eps_minus_3p_minus_4B_over_eps"], 3) for x in v["bridge8_W0_functional_beta"]]

    # ---------------- TOV
    pure = {k: {kk: (r(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "M_R_curve"} for k, v in tov["pure_bag_stars"].items()}
    hyb = {}
    for k, v in tov["hybrid_stars"].items():
        if v.get("maxwell", 1) is None:
            hyb[k] = {"maxwell": None, "note": v["note"], "bag_mu_at_p0_MeV": r(v.get("bag_mu_at_p0"), 5),
                      "bag_p_at_mu_939_MeV_fm3": r(v.get("bag_p_at_mu_939_MeV_fm3"), 5)}
            continue
        hyb[k] = {kk: (r(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("M_R_curve", "extrema")}
    hayward = {}
    import sys
    sys.path.insert(0, str(HERE.parent.parent.parent / "verification"))
    for name, B in (("quartic", 1.4292294716726e11), ("MS517", 517.0282 ** 4), ("MS250", 250.0 ** 4)):
        import run_dense_matter as RD
        hs = RD.hayward_scales(B)
        pb = tov["pure_bag_stars"].get(f"{name}|beta_massless", {})
        hayward[name] = {"ell_km": r(hs["ell_km"], 6), "M_crit_Hayward_Msun": r(hs["M_crit_Hayward_Msun"], 6), "M_baby_BGG_Msun": r(hs["M_baby_BGG_Msun"], 6),
                         "bag_star_M_max_Msun": r(pb.get("M_max"), 5), "bag_star_R_Mmax_km": r(pb.get("R_Mmax_km"), 5),
                         "M_bag_max_over_M_crit": r(pb.get("M_max", float("nan")) / hs["M_crit_Hayward_Msun"], 4),
                         "R_bag_max_over_ell": r(pb.get("R_Mmax_km", float("nan")) / hs["ell_km"], 4)}

    res = {
        "question": "Direction 2 (dense_matter): can baryonic matter, with no new parameter, stabilise the W = 0 phase of the NVG action (M* = g_s W, m_A = q_phi W), so that a compact core is a bag of restored-symmetry matter instead of a de Sitter vacuum of density U_W(0)?",
        "declared_before_compute": dec,
        "derivation": [
            "One-component action (verification/source_complete_solution_audit.energy_density): eps(n, y) = F_F(n, M_N y) + U(y) + C_v n^2/(2 y^2), C_v = g_omega^2/(q_phi W0)^2 = 1.672e-4 MeV^-2 (g_omega 10.12) or 2.433e-4 MeV^-2 (Bridge8 g_omega 12.2076). Because the vector mass is m_A = q_phi W, eps(n, y) >= C_v n^2/(2 y^2) -> +infinity as y -> 0 for every n > 0: the W = 0 point is not in the domain of any finite-energy state with baryons. In the grand-canonical form at fixed mu the y -> 0 state expels all baryons (n = mu y^2/C_v -> 0) and is the empty false vacuum with p = -U(0) < 0, never preferred. So the premise 'the scalar density lowers eps at small W' is overruled by the Stueckelberg (Gauss-law) vector energy, which grows as 1/W^2.",
            "d eps/dy at y = 1 is M_N n_s - C_v n^2 (+ U'(1) = 0): the scalar density pulls y below 1 only while M_N n_s > C_v n^2, i.e. below n_x ~ M_N/C_v ~ 0.7 fm^-3 (~4.6 n0); above it dense matter pushes W ABOVE W0 (Paper-2 'hardening'), asymptotically y^6 ~ C_v n^2/(lambda W0^4), y ~ n^(1/3).",
            "Negative control (vector mass frozen at q_phi W0, NOT the action): the in-medium Landau curvature at y = 0 is -lambda W0^4 + M_N^2 g k_F^2/(4 pi^2) (quartic) -> zero at k_c = 2 pi sqrt(lambda) W0^2/(sqrt(g) M_N) = 2530 MeV, n_c = 889 n0 (SNM); for U_MS, U''(0) = 0 so y = 0 is a local minimum at every n > 0 and the global switch is first order.",
            "Bridge8 two-condensate functional: M = g_W W - Phi. With Phi relaxed, the scalar-density pull on W is screened: d^2E/dW^2 at W = 0 is -lambda W0^2 - q_phi^2 A0^2 + g_W^2 kappa_eff with kappa_eff = (1/chi + 1/c2)^-1 <= c2 = 2677 MeV^2, i.e. at most +3.2e3 MeV^2 against -7.75e5 MeV^2: W = 0 stays a maximum and the nucleon mass is shed through the chiral field, so restoring W gains nothing and costs U_W(0).",
            "W ~ 0 phase EOS per the brief: eps = B + eps_matter, p = -B + p_matter with massless nucleons is an MIT-bag EOS p = (eps - 4B)/3 (exactly for SNM; leptons correct it at the 1e-3 level). Bridge8's own W = 0 functional with Stueckelberg on (quartic vector only) obeys the same law to |eps - 3p - 4B|/eps <= 1.5e-3 because quartic vector terms are traceless (Paper-2 theorem).",
            "Criterion D, general: for any matter phase rho + p = mu n + T s > 0, and in a static star p >= 0 inside the surface, so w = p/rho >= 0 everywhere; the vacuum part B is at most rho/4 (at the bag surface). p ~ -rho (Hayward core) needs mu n -> 0, i.e. no matter. A de Sitter bubble (p_in = -B) cannot be held by surrounding matter with p_out >= 0 across a wall of positive tension in the Laplace limit; GR gravastar solutions need an anisotropic shell that this functional does not contain.",
            "TOV: own integrator, author constants (K = 1.3234e-6 km^-2 per MeV/fm^3, G Msun/c^2 = 1.4766 km), piecewise across the Maxwell jump; hadronic envelope = Bridge8 beta table (law2.solve_beta_point, 0.1-30 n0) + SLy crust via nvg_forward_band_propagation_audit.build_eos(crust='sly', match='eps') as the session's producers. Stability: turning points with Bardeen-Thorne-Meltzer orientation and an explicit radial-mode (Chandrasekhar/Gondek) eigenvalue with rapid and slow conversion junction conditions (Pereira, Flores, Lugones 2018)."
        ],
        "validation": {
            "V1_TOV_constant_density_exact": {"pass": val["V1_constant_density"]["pass"], "max_rel_err_pc": max(abs(x["rel_err_pc_vs_Schwarzschild_interior"]) for x in val["V1_constant_density"]["rows"])},
            "V2_MIT_bag_145MeV": {"pass": val["V2_MIT_bag"]["pass"], "M_max_Msun": r(val["V2_MIT_bag"]["rows"]["145.0"]["M_max"], 5),
                                  "R_Mmax_km": r(val["V2_MIT_bag"]["rows"]["145.0"]["R_Mmax_km"], 5), "Pc_over_B": r(val["V2_MIT_bag"]["rows"]["145.0"]["Pc_over_B"], 5),
                                  "Witten_scaling_spread": val["V2_MIT_bag"]["witten_scaling_rel_spread"], "reference": val["V2_MIT_bag"]["reference"]},
            "V3_Walecka": {"pass": val["V3_Walecka"]["pass"], "deviation_from_declaration": val["V3_Walecka"]["deviation_from_declaration"],
                           "SW1986_C_s2_357.4": {k: r(val["V3_Walecka"]["SW1986_set"][k], 5) for k in ("kF_sat_fm", "EA_sat_MeV", "Mstar_over_M_sat", "K_MeV")},
                           "Walecka1974_C_s2_267.1": {k: r(val["V3_Walecka"]["Walecka1974_set"][k], 5) for k in ("kF_sat_fm", "EA_sat_MeV", "Mstar_over_M_sat", "K_MeV")},
                           "chiral_restoration_limit_kF_40fm": {k: r(v, 5) for k, v in val["V3_Walecka"]["SW1986_set"]["high_density_chiral_restoration_limit"][-1].items()}},
            "V4_Maxwell_analytic": {"pass": val["V4_Maxwell_analytic"]["pass"], "rel_err": val["V4_Maxwell_analytic"]["rel_err"],
                                    "canonical_vs_grand_canonical_mu_t": "agree to < 1e-6 in every first-order case (see transitions)"},
            "V5_producer_reproduction": {"Bridge8_M_max": r(tov["V5_bridge8_reproduction"]["M_max"], 6), "session_value": 2.0967079,
                                         "rel_dev": r(tov["V5_bridge8_reproduction"]["rel_dev"], 3), "pass": tov["V5_bridge8_reproduction"]["pass"],
                                         "frontier15_ell_km": r(val["V5_frontier15_scales"]["own"]["ell_km"], 6),
                                         "frontier15_M_crit": r(val["V5_frontier15_scales"]["own"]["M_crit_Hayward_Msun"], 6), "frontier15_pass": val["V5_frontier15_scales"]["pass"],
                                         "own_Bridge8_functional_vs_law2_eps_rel": [x["rel"] for x in b8["own_functional_vs_law2"]]},
            "V6_radial_modes": (None if rad is None else {"hadronic_w0sq_zero_Pc": rad["validation_hadronic"]["Pc_w0eq0"], "Pc_Mmax": rad["validation_hadronic"]["Pc_Mmax_TOV"],
                                                         "pass_hadronic": rad["validation_hadronic"]["pass"],
                                                         "bag_w0sq_zero_Pc_over_B": rad.get("validation_bag", {}).get("Pc_w0eq0_over_B"),
                                                         "bag_Pc_Mmax_over_B": rad.get("validation_bag", {}).get("Pc_Mmax_over_B"),
                                                         "pass_bag": rad.get("validation_bag", {}).get("pass")}),
        },
        "key_results": {
            "a_action_Stueckelberg_on": {"n_star": "does not exist", "per_config": act,
                                         "statement": "For both C_v (g_omega 10.12 and Bridge8 12.2076), all three potentials and SNM/beta: the global minimum never comes near y = 0; min over n/n0 in [0.05, 1e4] of y_glob is 0.9989 (quartic, MS517) and 0.981 (MS250); it crosses y = 1 near 3-6 n0 and grows to y = 4.9-7.9 at 1e4 n0. eps(n, y -> 0) = +infinity, so no transition, no Maxwell construction, no latent heat."},
            "a_negative_control_one_component": nc,
            "a_negative_control_quartic_order": nco,
            "a_bridge8_full_functional_snm_landscape": b8sum,
            "a_bridge8_full_functional_beta_W0_branch_minus_normal": b8beta,
            "b_bag_EOS": bagsum,
            "c_pure_bag_stars": pure,
            "c_hybrid_Bridge8_envelope_plus_bag_core": hyb,
            "c_radial_stability": rad,
            "c_hayward_vs_bag_scales": hayward,
            "extras": ext,
        },
    }
    (HERE / "result_draft_numbers.json").write_text(json.dumps(res, indent=1, default=str))
    print("ok")


if __name__ == "__main__":
    main()
