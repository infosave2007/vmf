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
                                    "canonical_vs_grand_canonical_mu_t": "agree to <= 1.2e-6 in every first-order SNM case (see transitions)"},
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
            "a_negative_control_quartic_order": {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v) for k, v in nco.items()},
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
    # ---------------- radial-mode summary (supersedes the turning-point orientation flags of partial_tov.json)
    radsum = {}
    for name, v in rad["hybrids"].items():
        rows = v["rows"]
        radsum[name] = {
            "p_t_MeV_fm3": r(v["p_t"], 5),
            "rapid": [{"Pc": r(x["Pc"], 5), "M": r(x["M"], 5), "core": x["core"], "w0_sq_km-2": r(x["w0_sq_km-2"], 4),
                       "n_unstable": x["n_negative_eigen_on_scan"]} for x in rows if x["conv"] == "rapid"],
            "slow": [{"Pc": r(x["Pc"], 5), "M": r(x["M"], 5), "core": x["core"], "w0_sq_km-2": r(x["w0_sq_km-2"], 4),
                      "n_unstable": x["n_negative_eigen_on_scan"]} for x in rows if x["conv"] == "slow"],
            "any_core_configuration_stable_rapid": v["any_core_config_stable_rapid"],
            "any_core_configuration_stable_slow": v["any_core_config_stable_slow"]}
    res["key_results"]["c_radial_stability"] = radsum
    for k in ("quartic|beta_massless", "MS517|beta_massless"):
        h = res["key_results"]["c_hybrid_Bridge8_envelope_plus_bag_core"][k]
        h["third_family_turning_point_flag_SUPERSEDED"] = h.pop("third_family", None)
        h.pop("third_family_candidate", None)
        h["stability_from_radial_modes"] = ("rapid conversion: every configuration with a W~0 core has >= 1 unstable radial mode "
                                            "(2 just after onset); slow conversion: a window of slow-stable hybrids exists (see c_radial_stability)")
    zp = {n: bag[n]["nc_vector_beta_bridge8_g12.2076"]["zero_pressure"]["mu_p0_MeV"] for n in bag}
    for n in ("quartic", "MS517", "MS250"):
        h = res["key_results"]["c_hybrid_Bridge8_envelope_plus_bag_core"].get(f"{n}|nc_vector_beta_bridge8_g12.2076")
        if h:
            h["bag_mu_at_p0_MeV"] = r(zp[n], 5)
            h["note"] = ("no Maxwell point: the W~0 phase WITH the (negative-control) vector term has lower pressure than Bridge8 at every "
                         "mu_n up to 3148 MeV (30 n0); its p = 0 point is at mu_n = %.0f MeV" % zp[n])
            h.pop("bag_p_at_mu_939_MeV_fm3", None)
    h = res["key_results"]["c_hybrid_Bridge8_envelope_plus_bag_core"].get("MS250|beta_massless")
    if h:
        h["note"] = ("no Maxwell point because the massless bag with B^(1/4) = 250 MeV already has p = %.0f MeV/fm^3 > 0 at mu_n = 939 MeV and "
                     "E/A(p=0) = 794 MeV < 930 MeV: W~0 matter would be absolutely stable, every compact star would be a pure bag star with "
                     "M_max = 0.673 Msun, excluded by the 2-Msun pulsars" % h["bag_p_at_mu_939_MeV_fm3"])

    res["verdict"] = "does_not_stabilize"
    res["criteria_verdicts"] = {
        "M": "FAIL. In the action (m_A = q_phi W) the W = 0 point is never a local minimum in matter. One-component action: eps(n, y) >= C_v n^2/(2 y^2) -> +inf, so W = 0 is unreachable for n > 0 and dense matter pushes y ABOVE 1 for n > 3.0-4.5 n0 (y = 4.9-7.9 at 1e4 n0); min_n y_glob = 0.981-0.999 for every potential, C_v and matter type. Bridge8 two-condensate model: W stays at 0.99-2.65 W0 up to 3000 n0; E(W=0) - E_min grows from 18.6 to 64.4 GeV/fm^3 (quartic), and the in-medium curvature at W = 0 is more tachyonic than in vacuum (m^2 = -7.75e5 -> -1.45e6 MeV^2, |m| 880 -> 1204 MeV); for U_MS the Stueckelberg term alone gives m^2 = -1.1e2 ... -6.8e5 MeV^2 (0.5 -> 3000 n0). Only the negative control (vector mass frozen, not the action) produces a W = 0 phase.",
        "D": "FAIL in every variant. Any matter phase has rho + p = mu n > 0 and p >= 0 inside a static star, so w = p/rho >= 0: massless bag cores have w in [0, 0.264], vector-stiffened cores w in [0, 0.64]; min |w + 1| = 1.000; the vacuum part B is at most rho/4 (0.47 rho with the vector term). The core is a self-bound bag-star interior (TOV perfect fluid with a surface at rho = 4B), not a Hayward/de Sitter core.",
        "H": "No p ~ -rho region exists, so ell = 2.2017 km, M_crit = 1.9369 Msun and M_baby = 0.7455 Msun cannot be re-derived from a matter core; they lose their basis rather than shift. A hypothetical bag phase with B = U_W(0) gives bag stars of M_max = 0.1115 Msun, R = 0.608 km (M_max/M_crit = 0.0576 and R/ell = 0.276 for any B), and hybrid configurations with Bridge8 envelopes that form only beyond the hadronic maximum (p_t = 781 MeV/fm^3 > P_c(M_max) = 377.5) and are radially unstable for rapid conversion. The NVG neutron-star maximum mass 2.097 Msun is unchanged.",
    }
    res["verdict_text"] = [
        "Matter does not stabilise W = 0 in the NVG action. The premise fails at its first step: in the action the vector mass is m_A = q_phi W, so the Gauss-law energy of the baryon charge, C_v n^2/(2 y^2), diverges as W -> 0 and dense matter pushes W UP (Paper-2 hardening), not down. For g_omega = 10.12 and Bridge8's 12.2076, for the quartic potential and both Paper-2 dilaton potentials (E_vac^(1/4) = 517 and 250 MeV), in symmetric and beta-equilibrated matter, there is no n_* (scanned to 1e4 n0), no first-order transition, no Maxwell point and no latent heat.",
        "The author's own frozen model (Bridge8, two condensates) gives the same answer for a second reason: the nucleon mass is shed through the chiral field (M*/M_N = 0.17 at 6 n0) while W stays locked, so restoring W gains nothing and costs U_W(0); W = 0 remains a maximum with an in-medium tachyon heavier than in vacuum (880 -> 1204 MeV between 0 and 3000 n0).",
        "Conditional (NOT the action): with the vector mass frozen at q_phi W0 (Paper-2 negative control) the one-component model does show chiral-restoration-like behaviour: quartic U, weakly first-order (y jumps by 2e-3) at 889 n0 (SNM) / 984 n0 (beta); U_MS517 first order at 189-208 n0 (p_t = 5.9e5-1.04e6 MeV/fm^3, Delta eps/eps < 1 percent); U_MS250 first order at 4.0 -> 6.3 n0 (SNM, p_t = 259 MeV/fm^3, Delta eps = 647 MeV/fm^3) and 4.5 -> 6.5 n0 (beta, p_t = 340 MeV/fm^3, Delta eps = 628 MeV/fm^3) with g_omega = 10.12 (Bridge8 g_omega: 4.8 -> 6.2 n0, p_t = 560 MeV/fm^3). The Bridge8 negative control still has no transition (E(W=0) - E_min -> 18.4, 9.1, 0.32 GeV/fm^3 for quartic, MS517, MS250).",
        "Bag EOS of the W ~ 0 phase (massless nucleons, B = U(0)): eps = 4B = 74.4 GeV/fm^3 (1.33e17 g/cm^3) at p = 0, n = 43.6 fm^-3 (SNM) / 38.2 fm^-3 (beta), E/A = 1706 / 1950 MeV, c_s^2 = 1/3: not absolutely stable. MS517: 37.2 GeV/fm^3, E/A = 1434 / 1640 MeV. MS250: 2.03 GeV/fm^3, E/A = 694 / 794 MeV < 930 MeV, i.e. absolutely stable, which would turn every compact star into a bag star with M_max = 0.673 Msun and is excluded by 2-Msun pulsars.",
        "TOV: pure bag stars have M_max = 0.1115 Msun, R = 0.608 km (B = U(0)), 0.158 Msun / 0.86 km (MS517), 0.673 Msun / 3.67 km (MS250); the vector-stiffened variant roughly doubles M_max (0.248, 0.347, 1.366 Msun). Hybrid stars with Bridge8 envelope + SLy crust: Maxwell points at mu_n = 1970 MeV, p_t = 781 MeV/fm^3, n_H = 9.2 n0 (quartic) and 1657 MeV, 401 MeV/fm^3, 6.1 n0 (MS517), both beyond the centre of the 2.097-Msun maximum-mass star (P_c = 377.5); density jumps 1.47 -> 39.4 and 0.98 -> 23.4 fm^-3; Seidov lambda = 36.3 and 31.4 against 2.05 and 1.99, violated 16-18-fold. Radial modes (validated: omega_0^2 = 0 at the hadronic and bag maxima to 5e-5 and 1e-6): with rapid conversion, physical here because W relaxes in ~1/m_W ~ 1e-24 s, every core configuration is unstable. Only slow conversion would allow sub-km W ~ 0 cores, in a sampled window of about 1.2-2.08 Msun.",
        "Criterion D fails in every case (w >= 0 in the core, min |w + 1| = 1), so the object is a quark-star-like bag star or a (radially unstable) hybrid star, never a Hayward de Sitter core. The 'de Sitter core of radius ell = 2.2 km' of Frontiers 4/15/16/22 is not replaced by a matter bag; M_crit = 1.9369 Msun and the baby-universe threshold 0.7455 Msun have no matter-supported core to rest on.",
    ]
    res["new_parameters"] = {"count": 0, "list": [],
                             "minimal_modification_statement": "No parameter value can make D pass with matter (rho + p = mu n > 0 is thermodynamic, not a parameter). For M alone, a W = 0 matter phase at stellar densities needs BOTH a structural change (a W-independent vector mass, i.e. the negative control, which drops the Stueckelberg form m_A = q_phi W of the action) AND a single-condensate nucleon mass (one-component action, not Bridge8) AND a dilaton scale E_vac^(1/4) <= 254 MeV (n_* = 5.94 n0 at 254 MeV; 13 n0 at 300 MeV; 208 n0 at 517 MeV). Separately, the massless bag becomes absolutely stable (excluded) for B^(1/4) < 293 MeV (beta) / 335 MeV (SNM), and its Maxwell point with Bridge8 reaches the centre of the 2.097-Msun star only for B^(1/4) <= 509 MeV.",
                             "discrete_choices": ["Stueckelberg on (action) vs off (negative control)", "U quartic vs U_MS 517 / 250 MeV", "SNM vs beta", "Maxwell (huge W-wall tension) rather than Gibbs", "rapid (W relaxes in 1e-24 s) vs slow conversion"]}
    res["consequences_for_cores"] = [
        "The W = 0 core of Frontiers 4/15/16/22 cannot be a bag of restored-symmetry matter in NVG: with baryons inside, the action makes W = 0 cost infinite energy (one-component) or >= U_W(0) and remain tachyonic (Bridge8). The earlier finding (W = 0 is a hilltop that rolls in ~1e-24 s) is made stronger, not weaker, by matter.",
        "Even a hypothetical bag core (brief's EOS) gives p >= 0, w in [0, 0.26]: interior Schwarzschild/TOV geometry with a surface, no inner horizon, no de Sitter region, no Hayward regularisation. Hence ell, M_crit = 1.9369 Msun and M_baby = 0.7455 Msun are not re-derived; for any B the bag-star scale is M_max = 0.0576 M_crit(B) and R(M_max) = 0.276 ell(B) (0.1115 Msun and 0.608 km for B = U_W(0)).",
        "Objects above the bag/hybrid maxima collapse; this mechanism supplies no regular core, so the Hayward remnant (Frontier 22), the ergoregion window (Frontier 16) and the baby-universe threshold (Frontier 15) keep whatever status they had from the vacuum analysis (none, per the earlier refutation).",
        "NVG neutron stars: no W ~ 0 core forms in the stable Bridge8 branch for B = U_W(0) or E_vac^(1/4) = 517 MeV (the Maxwell point lies beyond the 2.097-Msun centre); with the vector term kept in the W ~ 0 phase there is no Maxwell point up to 30 n0 at all. The NVG M_max = 2.097 Msun is unaffected.",
    ]
    res["caveats"] = [
        "Mean-field, T = 0, no nucleon Dirac-sea term (as in the author's functionals). The Dirac sea adds M^4 ln M terms that change the small-W curvature at the 1e-3 level of the quartic NC transition (its weak first-order jump y ~ 2e-3 already comes from the Fermi-sea log), not the Stueckelberg divergence.",
        "Maxwell construction only (local charge neutrality); a Gibbs mixed phase was not computed. The W-wall tension sigma = 3.06e8 MeV^3 favours Maxwell.",
        "Radial stability sampled at 9 central pressures per hybrid; slow-conversion window bracketed (quartic stable at P_c = 3e4 MeV/fm^3, unstable at 5e3 and 2e5; MS517 stable at 1.2e3-3e4, unstable at 6e2 and 2e5), not refined. The turning-point orientation flag 'stable_third_family = true' written to partial_tov.json for the quartic hybrid misread the cusp at onset and is superseded by the explicit eigenvalues (2 unstable modes just after onset, rapid).",
        "Rapid conversion is argued (W and the nucleon mass adjust on ~1/m_W ~ 1e-24 s; the proton fraction of the two beta-equilibrated phases differs only slightly), not derived from a rate calculation.",
        "Hybrids use the brief's massless-bag core inside the Bridge8 envelope; the one-component normal phase does not saturate nuclear matter (repository Q4 audit) and was not used as an envelope. n up to 1e4 n0 in the scans is a formal extrapolation of the functionals.",
        "V3 validation: the declared Walecka reference paired the 1986 couplings with the 1974 saturation point; both sets were computed and each reproduces its own published point (deviation from declaration recorded).",
        "Hayward scales use Frontier-4 constants (M_sun = 1.476625 km); TOV uses the producers' 1.4766 km (2e-5 relative).",
    ]
    res["files"] = {"declared": "declared_before_compute.json", "core": "dm_core.py", "driver": "run_dense_matter.py",
                    "radial_modes": "radial_modes.py", "nc_order": "nc_quartic_order.py", "thresholds": "extras.py", "assembler": "build_result.py",
                    "partials": ["partial_validation.json", "partial_scans.json", "partial_transitions.json", "partial_bridge8.json", "partial_bag.json",
                                 "partial_tov.json", "partial_radial.json", "partial_nc_quartic_order.json", "partial_extras.json"],
                    "logs": ["run_nc_order.log", "run_radial.log"]}
    (HERE / "result.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    print("ok")


if __name__ == "__main__":
    main()
