"""Regression test suite for Cycle 16 Frontiers 80-84 (External AI 6-Task Audit, strict SPEC-v2)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_spec_v2(json_name: str, py_name: str) -> dict:
    jp = VER / json_name
    pp = VER / py_name
    assert jp.is_file(), f"Missing artifact: {jp}"
    assert pp.is_file(), f"Missing source: {pp}"
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    assert data["gates"]["all_gates_passed"] is True, f"{json_name} failed gates: {data['gates']}"
    assert data["source_sha256"] == _sha256(pp), f"Stale source_sha256 in {json_name}"
    return data


def test_frontier80_pbh_s8_first_principles_and_planck_closure() -> None:
    d = _check_spec_v2(
        "nvg_frontier80_pbh_s8_first_principles_and_planck_closure_audit_results.json",
        "nvg_frontier80_pbh_s8_first_principles_and_planck_closure_audit.py",
    )
    pa = d["part_a_first_principles_pbh_derivation"]
    assert pa["negative_control_f_PBH_zero"]["P_iso_h3_Mpc3"] == 0.0
    assert pa["pure_gravitational_drag_can_reach_A_target"] is False
    assert pa["ungrown_pbh_bhl_can_unbind_k0p5_halos"] is False
    assert pa["ungrown_1e14_Msun_BHL_energy_ratio_f0p05_eps0p1"] < 1.0e-10
    assert pa["grown_F30_smbh_agn_feedback_at_1e14Msun"]["M_BH_1.00e+09_Msun"]["E_AGN_over_E_bind"] > 0.05

    pb = d["part_b_full_planck_desi_rsd_wl_closure"]
    assert pb["plik_bit_exact_verification"]["bit_exact_passed"] is True
    mc = pb["models_comparison"]
    assert mc["nvg_f19_abrupt_linear_drag"]["chi2_rsd_8"] > mc["nvg_c6_2pi_raw"]["chi2_rsd_8"] + 4.0
    assert pb["delta_chi2_vs_lcdm_with_shoes"]["nvg_pure_bhl_feedback_only"] < -8.0


def test_frontier81_prex2_crex_beyond_mf_and_hyperon_3bf_beta() -> None:
    d = _check_spec_v2(
        "nvg_frontier81_prex2_crex_beyond_mf_and_hyperon_3bf_beta_audit_results.json",
        "nvg_frontier81_prex2_crex_beyond_mf_and_hyperon_3bf_beta_audit.py",
    )
    pa = d["part_a_prex2_crex_beyond_mf"]
    best = pa["best_joint_model"]
    assert best["joint_chi2_PREX2_CREX"] < pa["f54_reference_chi2"]
    assert best["within_2sigma_individually"] is True
    assert abs(best["pull_alpha_D_Pb208_sigma"]) < 1.0
    assert pa["alphaD_wall_stiff_model"]["chi2_alpha_D_2"] > 20.0

    pb = d["part_b_hyperon_beta_3bf"]
    assert pb["neg_nucleonic_delta_only"]["M_max_Msun"] >= 2.08
    assert abs(pb["f56_su6_zero_3bf"]["M_max_Msun"] - 1.860) < 0.015
    assert len(pb["passing_2p08_with_live_hyperons"]) >= 1
    win = pb["passing_2p08_with_live_hyperons"][0]
    assert win["M_max_Msun"] >= 2.08
    assert win["f_Hyperon_at_Mmax_center"] > 0.01
    assert win["max_gibbs_duhem_rel"] < 1.0e-10
    assert win["passes_gw170817_lambda"] is True


def test_frontier82_qes_island_hayward_baby_universe() -> None:
    d = _check_spec_v2(
        "nvg_frontier82_qes_island_formula_hayward_baby_universe_audit_results.json",
        "nvg_frontier82_qes_island_formula_hayward_baby_universe_audit.py",
    )
    assert d["part_a_horizon_and_qes_solutions"]["scrambling_slowdown_Mcrit_plus_1e-5_over_5Msun"] > 100.0
    for q in d["part_a_horizon_and_qes_solutions"]["qes_island_solutions"]:
        assert 0.0 < q["delta_island_over_rp"] < 1.0e-70
    pb = d["part_b_page_curve_trajectories"]
    assert pb["neg_control_schwarzschild"]["final_S_page_remnant_over_S0"] < 0.01
    assert pb["neg_control_c_zero"]["final_S_no_island_over_S0"] == 0.0
    assert 0.05 < pb["hayward_saddle2_remnant_only"]["final_S_page_remnant_over_S0"] < 0.09
    assert pb["hayward_saddle3_with_baby_universe"]["S_baby_capacity_over_S0"] > 0.01


def test_frontier83_first_principles_theta_cp_bounce_baryogenesis() -> None:
    d = _check_spec_v2(
        "nvg_frontier83_first_principles_theta_cp_bounce_baryogenesis_audit_results.json",
        "nvg_frontier83_first_principles_theta_cp_bounce_baryogenesis_audit.py",
    )
    assert d["negative_control_zero_theta"]["at_T_EW"]["theta_dot_GeV"] == 0.0
    assert d["f14_matched_axion_trajectory_24pct_DM"]["at_T_0_today"]["passes_nEDM_bound"] is True
    assert d["channel1_pure_misalignment_eta_B"] < 1.0e-25
    assert all(r["overproduces_DM_at_TEW_131GeV"] is True for r in d["channel2_kinetic_axiogenesis_audit"])
    assert d["channel3_o3_theta_mesogenesis_bridge"]["T_star_F35_316p7MeV"]["natural_weak_strong_factor_in_window"] is True


def test_frontier84_ccsn_40msun_qcd_phase_transition_1d_hydro() -> None:
    d = _check_spec_v2(
        "nvg_frontier84_ccsn_40msun_qcd_phase_transition_1d_hydro_audit_results.json",
        "nvg_frontier84_ccsn_40msun_qcd_phase_transition_1d_hydro_audit.py",
    )
    runs = d["runs"]
    assert runs["run0_negative_control_pure_hadronic_40msun"]["second_qcd_bounce_t_ms"] is None
    assert runs["run1_15msun_standard_progenitor"]["T_peak_MeV"] < 145.0
    assert runs["run1_15msun_standard_progenitor"]["second_qcd_bounce_t_ms"] is None
    assert runs["run2a_40msun_smooth_crossover"]["second_qcd_bounce_t_ms"] is None
    assert any(
        r["reverses_infall_explosion"] and r["second_neutrino_burst_delay_ms"] is not None
        for r in runs["run2b_40msun_first_order_cep_scan"]
    )


def test_frontier85_kerr_hayward_qes_superselection_bekenstein() -> None:
    d = _check_spec_v2(
        "nvg_frontier85_kerr_hayward_qes_superselection_bekenstein_audit_results.json",
        "nvg_frontier85_kerr_hayward_qes_superselection_bekenstein_audit.py",
    )
    pa = d["part_a_rotating_kerr_hayward_qes"]
    scan = pa["spin_scan_fixed_a_star_10Msun"]
    assert abs(scan[0]["M_crit_Msun"] - 1.9369) < 5.0e-4
    assert abs(scan[-1]["M_crit_Msun"] - 6.095) < 0.02
    assert all(0.0 < r["qes_delta_over_rp_10Msun"] < 1.0e-70 for r in scan)
    assert pa["coupled_spindown_mass_gap_6p5Msun_a0p90"]["final_a_star"] > pa["coupled_spindown_10Msun_a0p90"]["final_a_star"] + 0.10
    assert pa["neg_control_classical_kerr_ell0_10Msun"]["final_S_page_over_S0_schw"] < 0.01

    pb = d["part_b_coleman_hawking_superselection_balance"]
    mat3 = pb["exact_matrix_verification"]["tripartite_pinched_64x4x2"]
    assert mat3["purity_mismatch_abs"] < 1.0e-12
    assert mat3["fixed_alpha_parent_entropy_nats"] < 1.0e-12
    assert pb["exact_matrix_verification"]["neg_control_no_baby_64x4x1"]["S_R_Rem_nats"] < 1.0e-12

    pc = d["part_c_bekenstein_and_species_audit"]
    uid = pc["universal_identities_a0"]
    assert uid["abs_err_two_thirds"] < 1.0e-12
    assert uid["abs_err_one_third"] < 1.0e-12
    assert all(r["below_bekenstein_bound"] for r in pc["spin_bekenstein_scan"])
    assert all(r["naive_remnant_violates_bekenstein"] and r["qes_plus_baby_respects_bekenstein"] for r in pc["mass_overflow_audit"])
