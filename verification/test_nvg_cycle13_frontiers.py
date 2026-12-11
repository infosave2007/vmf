"""Regression test suite for Cycle 13 Frontiers 34-39 (strict SPEC-v2 zero-evidence)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_spec_v2(json_name: str, py_name: str, *, expect_all_gates: bool = True) -> dict:
    jp = VER / json_name
    pp = VER / py_name
    assert jp.is_file(), f"Missing artifact: {jp}"
    assert pp.is_file(), f"Missing source: {pp}"
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    # T5 (2026-12-11): after the confirmed-error fixes some frontiers honestly fail a physical gate; those
    # tests pass expect_all_gates=False and check the NO_GO status explicitly.
    assert data["gates"]["all_gates_passed"] is expect_all_gates, f"{json_name} gates: {data['gates']}"
    assert data["source_sha256"] == _sha256(pp), f"Stale source_sha256 in {json_name}"
    return data


def test_frontier34_chi_direct_detection_overburden_cmb() -> None:
    d = _check_spec_v2(
        "nvg_frontier34_chi_direct_detection_overburden_cmb_audit_results.json",
        "nvg_frontier34_chi_direct_detection_overburden_cmb_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_coupling_cm2"] == 0.0
    assert neg["perturbative_born_rel_err"] < 0.01

    b = d["eos_benchmark"]
    assert b["underground_overburden_blind"] is True
    assert b["n_scatters_1p4km_rock"] > 500.0
    assert b["passes_Planck_CMB_100pct"] is True
    assert b["passes_MW_satellites_100pct"] is False
    assert d["mesogenesis_fraction"]["max_f_chi_allowed_by_MW_satellites_if_SM_W0_coupled"] < 0.10


def test_frontier35_nanograv_15yr_pta_o3_transition() -> None:
    d = _check_spec_v2(
        "nvg_frontier35_nanograv_15yr_pta_o3_phase_transition_audit_results.json",
        "nvg_frontier35_nanograv_15yr_pta_o3_phase_transition_audit.py",
    )
    assert d["negative_control_alpha_0"]["Omega_peak_h2"] == 0.0
    assert d["frozen_O3_explains_NANOGrav_15yr"] is False
    o3 = d["frozen_O3_transition"]
    assert 1.0e-4 < o3["f_sw_Hz"] < 1.0e-3
    assert o3["Omega_10nHz_h2"] < 1.0e-24
    assert any(r["reaches_PTA_band"] for r in d["counterfactual_supercooled_scan"])


def test_frontier36_lower_mass_gap_gw230529_gw190814() -> None:
    d = _check_spec_v2(
        "nvg_frontier36_lower_mass_gap_gw230529_gw190814_audit_results.json",
        "nvg_frontier36_lower_mass_gap_gw230529_gw190814_audit.py",
    )
    assert d["schwarzschild_negative_control_M_crit_Msun"] == 0.0
    ns = d["neutron_star_limits"]
    assert 350.0 < ns["M_1p4_Lambda"] < 700.0
    evs = {r["event"]: r for r in d["event_classifications"]}
    assert evs["GW170817_control_M1p4"]["predicted_nature"] == "Hadronic_Neutron_Star"
    assert evs["GW190814_secondary_M2p59"]["exceeds_uniform_Kepler_NS_limit"] is True
    assert evs["GW230529_median_M3p60"]["predicted_nature"] == "Regular_Hayward_BH"
    assert evs["GW230529_median_M3p60"]["predicted_Lambda"] == 0.0


def test_frontier37_void_intergalactic_magnetic_fields() -> None:
    d = _check_spec_v2(
        "nvg_frontier37_void_intergalactic_magnetic_fields_audit_results.json",
        "nvg_frontier37_void_intergalactic_magnetic_fields_audit.py",
    )
    assert d["zero_efficiency_control"]["B_eff_blazar_G"] == 0.0
    nh = d["non_helical_batchelor"]
    mh = d["max_helical_benchmark"]
    assert mh["passes_Fermi_lower_1e16G"] is True
    assert mh["passes_Planck_upper_1e9G"] is True
    assert mh["B_eff_blazar_G"] > 100.0 * nh["B_eff_blazar_G"]


def test_frontier38_prex2_crex_neutron_skin_tension() -> None:
    d = _check_spec_v2(
        "nvg_frontier38_prex2_crex_neutron_skin_tension_audit_results.json",
        "nvg_frontier38_prex2_crex_neutron_skin_tension_audit.py",
    )
    benches = {r["model"]: r for r in d["published_edf_benchmarks"]}
    assert benches["Exp_Center_Control"]["joint_chi2_PREX2_CREX"] == 0.0
    nvg = d["nvg_bridge8_eval"]
    assert nvg["within_2sigma_individually"] is True
    assert nvg["joint_chi2_PREX2_CREX"] < benches["NL3"]["joint_chi2_PREX2_CREX"]
    assert nvg["reproduces_prex2_minus_crex_gap_within_1sigma"] is False


def test_frontier39_positivity_bounds_and_lambda_ladder() -> None:
    d = _check_spec_v2(
        "nvg_frontier39_positivity_bounds_and_lambda_ladder_audit_results.json",
        "nvg_frontier39_positivity_bounds_and_lambda_ladder_audit.py",
    )
    pa = d["part_a_s_matrix_positivity"]
    assert abs(pa["cs2_at_X_cross"] - 1.0) < 1.0e-12
    assert pa["negative_control_beta_neg"]["passes_adams_positivity"] is False
    assert pa["physical_branch"]["passes_adams_positivity"] is True
    assert d["part_b_cosmological_constant_ladder"]["integer_W0_ladder_explains_Lambda"] is False


def test_frontier34b_dark_vector_wd_resolution() -> None:
    d = _check_spec_v2(
        "nvg_frontier34b_dark_vector_wd_resolution_audit_results.json",
        "nvg_frontier34b_dark_vector_wd_resolution_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["GD0_M_max_Msun"] < 0.80
    assert neg["epsilon0_sigma_chi_p_cm2"] == 0.0
    assert neg["weak_born_rel_err"] < 0.01
    assert neg["max_thermo_residual_MeV_fm3"] < 1.0e-7

    pa = d["part_a_tov_dark_vector"]
    b3000 = pa["benchmark_GD_3000"]
    assert b3000["M_max_Msun"] >= 2.00
    assert b3000["g_N_WD"] == 0.0

    m_scan = {r["m_WD_MeV"]: r for r in d["part_b_sidm_mediator_scan"]["m_WD_scan"]}
    assert m_scan[300.0]["passes_Bullet_100pct"] is True
    assert m_scan[400.0]["passes_Bullet_100pct"] is True
    assert m_scan[150.0]["perturbative_gD_lt_4pi"] is True
    assert m_scan[150.0]["passes_Bullet_17pct_subdominant"] is True

    c350 = {
        r["epsilon"]: r
        for r in d["part_c_kinetic_mixing_portal"]["benchmarks"]["dark_QCD_100pct_350MeV"]["epsilon_scan"]
    }
    eps1e8 = c350[1.0e-8]
    assert eps1e8["passes_DarkSide50_proton_100pct"] is True
    assert eps1e8["passes_CRESST3_100pct"] is True
    assert eps1e8["passes_MW_satellites_100pct"] is True
    assert eps1e8["passes_XQC_100pct"] is True
    assert eps1e8["passes_Planck_CMB_100pct"] is True


def test_frontier34c_wd_em_nuclear_magnetic_portals() -> None:
    d = _check_spec_v2(
        "nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit_results.json",
        "nvg_frontier34c_wd_em_nuclear_magnetic_portals_audit.py",
    )
    pa = d["part_a_electromagnetic_portal"]
    assert pa["negative_controls"]["zero_eps_Gamma_ee_GeV"] == 0.0
    assert pa["negative_controls"]["zero_eps_delta_a_mu"] == 0.0
    for row in pa["mass_scan"]:
        assert row["dark_decay_to_2chi_open"] is False
        assert row["tau_WD_s_at_1e8"] < 0.01
        assert row["delta_a_mu_at_1e8"] < 1.0e-18

    pb = d["part_b_nuclear_portal"]
    assert pb["negative_controls"]["zero_epsB_VMD_eps_eff"] == 0.0
    assert pb["kinetic_mixing_cross_section_suppression_q4_mW04"] < 1.0e-12
    assert 0.05 < pb["VMD_conversion_ratio_e_over_gNW"] < 0.08
    b350 = pb["benchmarks"]["dark_QCD_350MeV"]
    assert 1.0e-9 < b350["eps_eff_from_loop_epsB_1e7"] < 1.0e-8
    assert b350["delta_V_pp_at_1p5fm_MeV_eps1e8"] < 1.0e-14

    pc = d["part_c_magnetic_portal"]
    assert pc["negative_control_zero_gD_zeeman_MeV"] == 0.0
    c350 = pc["benchmarks"]["dark_QCD_350MeV"]
    assert c350["ALPS_II_strictly_insensitive"] is True
    assert c350["chi_Zeeman_splitting_magnetar_1e15G_MeV_eps1e8"] < 1.0e-8


def test_frontier40_joint_heldout_bridge8_and_type2_hayward() -> None:
    d = _check_spec_v2(
        "nvg_frontier40_joint_heldout_bridge8_and_type2_hayward_audit_results.json",
        "nvg_frontier40_joint_heldout_bridge8_and_type2_hayward_audit.py",
    )
    pa = d["part_a_joint_heldout_bridge8"]
    m_base = pa["models"]["Bridge8_baseline"]
    m_soft = pa["models"]["Bridge8_Soft"]
    assert 24.0 < m_base["chi2_8"] < 26.5
    assert m_base["p_value_nu8"] < 0.01
    assert m_soft["chi2_8"] < 15.0
    assert m_soft["p_value_nu8"] > 0.05
    assert 0.03 < m_soft["p_value_nu6_2fitted"] < 0.05
    assert m_soft["passes_strict_prereg_all_z_lt_2"] is False
    assert m_soft["ground_state_audit"]["valid"] is True
    assert m_soft["p_value_noJ0614_nu7"] > 0.40
    assert m_soft["predictions"]["1_Mmax_J0740"] > 2.05

    dhn = pa["dirac_hartree_finite_nuclei"]
    assert 4.9 <= dhn["Bridge8_Soft"]["O16"]["spin_orbit_1p_neutron_MeV"] <= 7.4
    assert dhn["Bridge8_Soft"]["Ca48"]["Delta_R_np_fm"] < dhn["Bridge8_baseline"]["Ca48"]["Delta_R_np_fm"]

    pb = d["part_b_type2_abelian_higgs_hayward"]
    assert pb["static_scalar_nogo_control"]["stably_supports_W0_without_gauge_field"] is False
    assert pb["static_scalar_nogo_control"]["m_tachyon_MeV"] > 800.0
    assert pb["type2_abelian_higgs"]["is_strictly_type2"] is True
    assert pb["type2_abelian_higgs"]["kappa_GL"] > 1.0
    assert pb["type2_abelian_higgs"]["landau_zero_mode_scan"][-1]["stable_symmetric_core"] is True
    aniso = pb["anisotropic_hayward_stress_energy_at_Bc2"]
    assert abs(aniso["rho_plus_pr_MeV4"]) < 1.0e-8
    assert aniso["rho_plus_pt_MeV4"] > 0.0
    assert -0.10 < aniso["uniform_field_w_avg"] < 0.0
    assert 0.0 < aniso["anisotropy_pt_minus_pr_over_rho"] < 1.50

    pc = d["part_c_polyakov_qcd_curvature_kappa2"]
    assert abs(pc["mu_B_negative_control_odd_derivative_MeV_inv"]) < 1.0e-5
    assert 0.008 <= pc["sigma_half_height"]["kappa2_h50"] <= 0.020
    assert 0.008 <= pc["chiral_inflection"]["kappa2_h50"] <= 0.020
    assert pc["lattice_qcd_benchmarks"]["within_HotQCD_1sigma"] is True


def test_frontier41_independent_heldout_omega_sigma_kappa2_and_cascade() -> None:
    d = _check_spec_v2(
        "nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit_results.json",
        "nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit.py",
    )
    pa = d["part_a_independent_heldout_bridge8_soft"]
    soft = pa["models"]["Bridge8_Soft"]
    assert pa["soft_passes_genuine_independent_heldout_abs_z_lt_2"] is True
    assert soft["all_independent_heldout_abs_z_lt_2"] is True
    assert 1.1 < soft["J0737A_I_1e45_g_cm2"] < 2.0
    assert 2.74 < soft["M_thres_mean_Msun"] < 3.40

    pb = d["part_b_omega_sigma_vector_weakening"]
    assert pb["saturation_invariance_n_le_n0_max_rel_diff"] < 1.0e-12
    best = pb["best_causal_localized_full_audit"]
    assert best["max_gibbs_duhem_rel"] < 1.0e-10
    assert best["causal_core"] is True
    assert best["spinodal_triggered"] is False
    bf = best["full_8term"]
    assert bf["ground_state_n_abnormal"] == 0
    assert bf["passes_all_z_lt_2"] is True
    assert bf["chi2_8"] < 10.0

    pd = d["part_d_pnjl_kappa2_robustness_scan"]
    assert len(pd["perturbations"]) == 9
    assert pd["all_9_inside_lattice_band_0p008_to_0p018"] is True
    assert pd["kappa2_fractional_spread"] < 0.15

    pe = d["part_e_j0614_nicer_sensitivity"]
    assert 0.4 < pe["critical_shift_for_z_eq_2_km"] < 0.8


def test_frontier42_coupled_w_gauge_gr_monopole_nogo() -> None:
    d = _check_spec_v2(
        "nvg_frontier42_coupled_w_gauge_gr_monopole_nogo_audit_results.json",
        "nvg_frontier42_coupled_w_gauge_gr_monopole_nogo_audit.py",
    )
    pa = d["part_a_zero_monopole_and_electric_nogo"]
    assert pa["test_a1_neutral_sourceless_W_gr"]["all_fail_to_form_static_regular_core"] is True
    assert pa["test_a2_electric_baryonic_A0_W_gr"]["A0_makes_W0_more_tachyonic_and_pushes_W_above_W0"] is True
    assert pa["test_a3_abelian_maxwell_divB_constraint"]["spherical_B_r_possible_without_monopole"] is False

    bfm = d["part_b_dirac_vs_nonabelian_bfm_monopole"]["test_b2_su2_bfm_monopole_beta_2p5300"]
    assert bfm["max_bvp_rms_residual"] < 1.0e-5
    assert bfm["continuation_rows"][-1]["min_N"] < 0.35
    assert bfm["continuation_rows"][-1]["exterior_RN_metric_max_abs_err"] < 1.0e-4

    ver = d["part_c_decisive_verdict"]
    assert ver["abelian_zero_monopole_regular_bh_exists"] is False
    assert ver["electric_baryonic_A0_stabilizes_W0"] is False
    assert ver["nonabelian_su2_monopole_smooth_core_exists"] is True
    assert ver["astrophysical_collapse_in_current_abelian_nvg_creates_regular_bh_or_baby_universe"] is False


def test_frontier43_microphysical_delta1232_j0614() -> None:
    d = _check_spec_v2(
        "nvg_frontier43_microphysical_j0614_delta_isobar_w_portal_audit_results.json",
        "nvg_frontier43_microphysical_j0614_delta_isobar_w_portal_audit.py",
    )
    scan = d["part_a_delta1232_quartet_scan"]
    assert len(scan) == 8
    assert scan[0]["spinodal_triggered"] is True
    best = d["best_microphysical_delta_candidate"]
    assert best["max_gibbs_duhem_rel"] < 1.0e-10
    assert best["max_delta_fraction_at_n_le_n0"] < 1.0e-9
    assert best["causal_core"] is True
    assert 2.02 <= best["M_max_Msun"] <= 2.15
    assert 12.0 <= best["R_144_static_km"] <= 12.40
    assert best["full_8term"]["chi2_8"] < 10.0


def test_frontier44_exact_1pi_rhf_symmetry_energy() -> None:
    d = _check_spec_v2(
        "nvg_frontier44_rhf_one_pion_exchange_symmetry_energy_audit_results.json",
        "nvg_frontier44_rhf_one_pion_exchange_symmetry_energy_audit.py",
    )
    pa = d["part_a_exact_1pi_fock"]
    assert pa["quadrature_rel_diff_nq14_vs_nq22"] < 1.0e-3
    assert pa["isospin_exchange_symmetry_rel_err"] < 1.0e-12
    canon = pa["canonical_gp_one_third"]
    assert -12.0 < canon["Delta_L_1pi_MeV"] < -9.0
    b8 = pa["bridge8_L60_shifted_by_canonical_1pi"]
    assert 47.0 < b8["L_shifted_MeV"] < 52.0
    pb = d["part_b_lambda_v_zero_parameter_reduction"]
    assert pb["RHF_1pi_gp_one_third_Lambda_v_0"]["predicted_L_MeV"] < pb["Hartree_no_pions_Lambda_v_0"]["predicted_L_MeV"] - 2.0


def test_frontier45_dark_sector_w_phase_transition_unification() -> None:
    d = _check_spec_v2(
        "nvg_frontier45_dark_sector_w_phase_transition_gw_baryo_wd_unification_results.json",
        "nvg_frontier45_dark_sector_w_phase_transition_gw_baryo_wd_unification.py",
    )
    pa = d["part_a_scale_and_lattice_decoupling"]
    assert pa["lattice_Nf2p1_smooth_crossover_undisturbed"] is True
    assert 0.85 <= pa["ratio_m_WD_over_T_D_star"][0] <= 1.05
    assert pa["wd_350MeV_decays_well_before_BBN_1s"] is True
    rows = d["part_b_two_bath_xi_D_scan"]
    assert all(r["Delta_Neff_post_WD_decay_at_BBN"] < 0.12 for r in rows)
    assert len(d["joint_viable_xi_D_values"]) >= 2
    assert 0.8 in d["joint_viable_xi_D_values"]


def test_frontier46_practical_applications_benchmarks() -> None:
    d = _check_spec_v2(
        "nvg_frontier46_practical_applications_benchmarks_audit_results.json",
        "nvg_frontier46_practical_applications_benchmarks_audit.py",
    )
    s1 = d["study1_hayward_anti_outlier_compander"]
    kv4 = s1["kv_cache_compression"]["4bit"]
    assert kv4["Hayward_H3"]["overall_SQNR_dB"] > kv4["Uniform"]["overall_SQNR_dB"] + 2.0
    assert s1["audio_limiter_THD_percent"]["amp_0.35"]["Hayward_H3_THD_pct"] < 0.6

    s2 = d["study2_cuscuton_kinetic_damper"]["sensor_spike_15x"]
    assert s2["Cuscuton_Damper"]["peak_actuator_torque"] < s2["Linear_PD"]["peak_actuator_torque"] * 0.25
    assert s2["Cuscuton_Damper"]["spike_position_kick"] < s2["Hard_Clamped_PD"]["spike_position_kick"] * 0.35

    s3 = d["study3_cumulant_early_warning_monitor"]
    assert s3["ai_logit_collapse"]["Cumulant_Monitor_ROC_AUC"] > 0.90
    assert s3["bearing_micro_impacts"]["SNR_-10dB"]["Cumulant_KappaSig2_ROC_AUC"] > 0.95

    s4 = d["study4_passive_linkk_eis_validator"]
    assert s4["Passive_LinKK_ROC_AUC"] > 0.99


def test_frontier47_dynamic_bh_interior_bounce_no_monopole() -> None:
    d = _check_spec_v2(
        "nvg_frontier47_dynamic_bh_interior_bounce_no_monopole_audit_results.json",
        "nvg_frontier47_dynamic_bh_interior_bounce_no_monopole_audit.py",
    )
    ctrl0 = d["control0_schwarzschild_interior"]
    assert ctrl0["max_hamiltonian_rel_err"] < 1.0e-10
    assert ctrl0["max_kretschmann_rel_err"] < 1.0e-7

    pa = d["part_a_dynamic_scalar_W_interior"]
    assert len(pa) == 3
    assert all(r["collapsed_to_singularity"] and r["max_hamiltonian_rel_err"] < 1.0e-9 for r in pa)

    pb = d["part_b_isotropic_chi_mimetic_interior"]
    assert len(pb) == 3
    assert all(r["shear_singularity_confirmed"] and r["max_hamiltonian_rel_err"] < 1.0e-9 for r in pb)

    pc = d["part_c_anisotropic_polymer_bounce"]
    assert len(pc["rows"]) == 5
    assert 0.31 < pc["fitted_R_min_scaling_exponent_vs_M"] < 0.36
    assert pc["K_bounce_fractional_spread"] < 0.10
    assert all(r["white_hole_horizon_reached"] and r["max_abs_H_eff"] < 1.0e-9 for r in pc["rows"])


def test_frontier48_polymer_bh_exterior_ppn_shadow() -> None:
    d = _check_spec_v2(
        "nvg_frontier48_polymer_bh_exterior_ppn_shadow_qnm_audit_results.json",
        "nvg_frontier48_polymer_bh_exterior_ppn_shadow_qnm_audit.py",
    )
    ctrl0 = d["control0_schwarzschild_exterior"]
    assert abs(ctrl0["R_ph_over_M"] - 3.0) < 1.0e-3
    assert ctrl0["max_abs_H_ext"] < 1.0e-11
    pa = d["part_a_global_aos_ell_nvg_exterior"]
    assert len(pa) == 4
    assert all(r["max_abs_H_ext"] < 1.0e-9 for r in pa)
    pb = d["part_b_cassini_ppn_constraint"]
    assert pb["global_ell_poly_max_km"] < 1.0e-5
    assert pb["planck_scale_passes_Cassini"] is True


def test_frontier49_full_4meson_rhf_symmetry_energy() -> None:
    d = _check_spec_v2(
        "nvg_frontier49_full_rhf_sigma_omega_rho_pi_symmetry_audit_results.json",
        "nvg_frontier49_full_rhf_sigma_omega_rho_pi_symmetry_audit.py",
    )
    pa = d["part_a_channel_decomposition_bridge8"]
    assert pa["quadrature_rel_diff_nq14_vs_nq22"] < 1.0e-4
    assert pa["channels"]["sigma"]["Delta_L_MeV"] > 40.0
    pb = d["part_b_zero_isovector_discovery"]
    assert 26.0 < pb["J_generated_MeV"] < 33.0
    pc = d["part_c_lambda_v_zero_stiffness_audit"]
    assert pc["Full_RHF_Lambda_v_0"]["g_rho"] < 4.0
    assert pc["Full_RHF_Lambda_v_0"]["L_MeV"] > pc["Hartree_Lambda_v_0"]["L_MeV"]


def test_frontier50_bounce_compression_rd_and_lossless() -> None:
    d = _check_spec_v2(
        "nvg_frontier50_bounce_compression_rd_and_lossless_audit_results.json",
        "nvg_frontier50_bounce_compression_rd_and_lossless_audit.py",
    )
    gp16 = d["part_a_gish_pierce_uniform_vs_hayward_lut"]["levels_16"]
    assert gp16["Block_Uniform"]["mse"] < gp16["Block_Hayward_LUT"]["mse"]
    assert gp16["Block_Uniform"]["split_bytes"] < gp16["Block_Hayward_LUT"]["split_bytes"]
    pb = d["part_b_lossy_upgrades"]
    assert pb["outlier_split_heavy_q4"]["mse_improvement_factor"] > 3.0
    assert pb["cumulant_adaptive_routing_12layers"]["size_savings_vs_fixed_q5_concat_pct"] > 5.0
    pc = d["part_c_lossless_rotate_left1"]
    assert all(r["F32_bit_exact_roundtrip"] and r["BF16_bit_exact_roundtrip"] for r in pc)
    assert all(r["BF16_size_reduction_pct"] > 0.5 for r in pc)


def test_frontier51_dark_core_halo_hess_gw170817() -> None:
    d = _check_spec_v2(
        "nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit_results.json",
        "nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit.py",
    )
    pa = d["part_a_frozen_GD3000_sequences"]
    assert abs(pa[0]["M_max_Msun"] - 2.086) < 0.015
    assert pa[-1]["halo_formed_at_Mmax"] is True and pa[-1]["M_max_Msun"] > 2.35
    assert all(r["hess_j1731_1sigma_hit"] is False for r in pa)
    pb_zero = d["part_b_compact_core_controls"]["GD_0_free_fermion"]
    assert any(r["hess_j1731_1sigma_hit"] is True for r in pb_zero)
    pc = d["part_c_gw170817_tidal_u_curve_GD3000"]
    assert 0.04 < pc["f_DM_max_GW170817"] < 0.085
    assert pc["rows"][2]["Lambda_1p36"] < pc["rows"][0]["Lambda_1p36"]
    assert pc["rows"][-1]["Lambda_1p36"] > 1500.0


def test_frontier52_sn1987a_wd_emission_bns_flash_511kev() -> None:
    d = _check_spec_v2(
        "nvg_frontier52_sn1987a_wd_emission_bns_flash_511kev_audit_results.json",
        "nvg_frontier52_sn1987a_wd_emission_bns_flash_511kev_audit.py",
    )
    pa = d["part_a_sn1987a_transport_350MeV"]
    assert pa["T_c_35MeV_cool"][0]["L_cool_erg_s"] == 0.0
    pb = d["part_b_refined_darkside20k_ship_corridor"]
    assert pb["cool_PNS_35MeV_max_L_erg_s"] < 3.0e52
    assert pb["upper_DarkSide20k_SHiP_corridor_eps_8e_9_to_2p84e_8_open"] is True
    pc = d["part_c_511kev_smm_nogo_vs_bns_flash"]
    assert pc["W_D_explains_511keV_excess"] is False
    assert pc["max_W_D_Galactic_positron_rate_per_s_eps_ge_BBN"] < 1.0e35
    assert pc["BNS_naked_fireball_L_out_50km_eps_1e_9_erg_s"] > 1.0e51
    assert pc["BNS_naked_fireball_L_out_50km_eps_1e_8_erg_s"] < 1.0e42


def test_frontier53_delta1232_durca_cooling_hot_bns() -> None:
    d = _check_spec_v2(
        "nvg_frontier53_delta1232_durca_cooling_hot_bns_gamma_th_audit_results.json",
        "nvg_frontier53_delta1232_durca_cooling_hot_bns_gamma_th_audit.py",
    )
    pa = d["part_a_durca_cooling_comparison"]
    assert pa["Bridge8Soft_no_Delta"]["M_dUrca_N_Msun"] > 1.95
    assert 1.55 < pa["Bridge8Soft_with_Delta1232"]["M_dUrca_N_Msun"] < 1.75
    assert pa["Bridge8Soft_with_Delta1232"]["Cas_A_1p45Msun_safe_below_dUrca"] is True
    pb = d["part_b_hot_bns_thermal_gamma_th"]["rows"]
    row_15_30 = next(r for r in pb if abs(r["n_over_n0"] - 1.5) < 1.0e-6 and abs(r["T_MeV"] - 30.0) < 1.0e-6)
    assert row_15_30["Delta_Gamma_th"] < -0.35
    pc = d["part_c_et_ce_fpeak_and_collapse"]
    assert pc["Delta_f_peak_GW170817_Hz"] > 180.0
    assert 2.74 < pa["Bridge8Soft_with_Delta1232"]["M_thres_mean_Msun"] < 3.40


def test_frontier54_dd_rhf_lambda_v_zero_prex2_crex() -> None:
    d = _check_spec_v2(
        "nvg_frontier54_dd_rhf_lambda_v_zero_and_prex2_crex_audit_results.json",
        "nvg_frontier54_dd_rhf_lambda_v_zero_and_prex2_crex_audit.py",
    )
    assert d["part_a_analytic_dd_slope_theorem"]["abs_diff_MeV"] < 1.0e-3
    pb = d["part_b_dd_rhf_lambda_v_zero_scan"]
    assert all(r["Lambda_v"] == 0.0 for r in pb)
    assert abs(pb[4]["L_MeV"] - 48.0) < 0.05
    assert 27.0 < pb[6]["J_MeV"] < 32.0 and 40.0 < pb[6]["L_MeV"] < 55.0
    pc = d["part_c_prex2_crex_skin_evaluation"]
    assert pc["DD_RHF_48_with_tensor"]["joint_chi2_PREX2_CREX"] < pc["Const_RHF_107"]["joint_chi2_PREX2_CREX"] - 3.0
    assert abs(pc["DD_RHF_48_with_tensor"]["pull_skin_gap_sigma"]) > 1.2


def test_frontier55_airbag_bh_wh_echoes_frb() -> None:
    d = _check_spec_v2(
        "nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit_results.json",
        "nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit.py",
    )
    pa = d["part_a_curvature_gated_airbag"]
    assert pa["log10_S_at_Sun_surface"] < -120.0
    assert pa["photon_sphere_rel_shift_10Msun"] < 1.0e-10
    assert abs(pa["K_core_over_analytic"] - 1.0) < 1.0e-3
    assert pa["canonical_postbounce_squeezing_check"]["squeezing_obstruction_confirmed"] is True
    pb = d["part_b_ligo_et_echo_cavities"]
    assert 200.0 < pb[0]["dt_echo_lPlanck_ms"] < 250.0
    assert 10.0 < pb[1]["dt_echo_lQCD_ms"] < 25.0
    pc = d["part_c_rovelli_vidotto_tunneling_and_frb_bounds"]
    assert pc["tau_HR_10Msun_yr"] > 1.0e25
    assert 1.0e11 < pc["BRV_exploding_today_freq_Hz"] < 3.0e12
    assert pc["FRB_1GHz_lifetime_over_universe_age"] > 1.0e4


def test_frontier56_hyperon_puzzle_delta1232_phi_meson() -> None:
    d = _check_spec_v2(
        "nvg_frontier56_hyperon_puzzle_delta1232_and_phi_meson_audit_results.json",
        "nvg_frontier56_hyperon_puzzle_delta1232_and_phi_meson_audit.py",
    )
    bm = d["benchmarks"]
    assert abs(bm["N_Delta"]["M_max_Msun"] - 2.086) < 0.015
    assert bm["N_Y_no_phi"]["M_max_Msun"] < 1.75
    assert bm["N_Delta_Y_phi_SU6"]["onsets_n_over_n0"]["Xi-"] > bm["N_Y_phi_SU6"]["onsets_n_over_n0"]["Xi-"]
    assert bm["N_Delta_Y_phi_SU6"]["mu_e_at_4n0_MeV"] < bm["N_Y_phi_SU6"]["mu_e_at_4n0_MeV"]
    assert d["summary"]["min_alpha_phi_for_Mmax_2p00"] >= 2.0


def test_frontier57_delta_bulk_viscosity_and_cooling_curves() -> None:
    d = _check_spec_v2(
        "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit_results.json",
        "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit.py",
    )
    pa = d["part_a_hot_bns_bulk_viscosity"]
    assert pa["negative_controls"]["zero_gamma_zeta"] == 0.0
    r15 = next(r for r in pa["summary_by_density"] if abs(r["n_over_n0"] - 1.5) < 0.01)
    assert r15["peak_zeta_ratio_Delta_over_NoDelta"] > 2.0
    # T5 fix: dUrca lambda ~ T^4. gamma(3 n0, 10 MeV) is now ~5e5 s^-1 (was 5.4e3 with T^2), within a decade of
    # the ~1e6 s^-1 literature value; the zeta peak moves from 10 MeV to the 5 MeV grid point.
    g = next(r for r in pa["curves"]["Nucleon_Only"] if abs(r["n_over_n0"] - 3.0) < 0.01 and abs(r["T_MeV"] - 10.0) < 0.01)
    assert 1.0e5 < g["gamma_s_inv"] < 1.0e7
    assert abs(g["gamma_s_inv"] - 5.359e5) / 5.359e5 < 1.0e-3
    assert r15["Delta_peak_T_MeV"] == 5.0 and r15["NoDelta_peak_T_MeV"] == 5.0
    assert abs(r15["Delta_min_tau_damp_ms"] - 4.614) < 0.01
    pb = d["part_b_1d_ns_cooling_curves"]
    assert pb["negative_controls"]["zero_nu_L_nu_erg_s"] == 0.0
    assert pb["negative_controls"]["M_1p45_has_dUrca"] is False
    assert pb["negative_controls"]["M_1p65_has_dUrca"] is True
    obs = pb["observational_comparison"]
    assert 1.4e6 < obs["Cas_A_1p45_Fe_K"] < 3.0e6
    assert obs["fast_vs_slow_ratio_at_11kyr"] > 2.0


def test_frontier58_sidm_gravothermal_ns_capture_adm() -> None:
    d = _check_spec_v2(
        "nvg_frontier58_sidm_gravothermal_jwst_bh_seeds_and_adm_coincidence_audit_results.json",
        "nvg_frontier58_sidm_gravothermal_jwst_bh_seeds_and_adm_coincidence_audit.py",
    )
    pa = d["part_a_sidm_gravothermal_collapse"]
    assert pa["negative_control_sigma0_tc_is_inf"] is True
    v4000 = next(r for r in pa["velocity_scan"] if abs(r["v_km_s"] - 4000.0) < 1.0)
    assert v4000["m350_sigma_T_cm2_g"] < 0.50
    pb = d["part_b_ns_dark_capture_and_self_capture"]
    assert pb["negative_control_eps0_sigma_cm2"] == 0.0
    assert pb["max_f_DM_accreted"] < 1.0e-4
    pc = d["part_c_adm_coincidence_and_relic_clearance"]
    assert pc["symmetric_component_cleanly_annihilated"] is True
    assert 0.15 < pc["equal_asymmetry_Omega_chi_over_Omega_DM"] < 0.22


def test_frontier59_kerr_airbag_pg_and_rw_echoes() -> None:
    d = _check_spec_v2(
        "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit_results.json",
        "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit.py",
        expect_all_gates=False,
    )
    assert d["status"] == "NO_GO_FRONTIER59_BOLTZMANN_ECHO_BELOW_ET_THRESHOLD"
    g = d["gates"]
    assert g["G1_negative_controls_shadow_and_zero_echo"] and g["G2_kerr_cauchy_mass_inflation_and_ngeht_shadow_safe"]
    assert g["G3_pg_chart_smooth_bounce_finite_tau_and_bounded_K"] and not g["G4_rw_unitarity_and_et_echo_waveform_snr"]
    pa = d["part_a_kerr_airbag_cauchy_stability"]
    assert abs(pa["negative_control_a0_b_over_M"] - pa["exact_schwarzschild_3sqrt3"]) < 1.0e-7
    m87 = next(r for r in pa["kerr_airbag_scan"] if r["target"] == "M87_star_6p5e9Msun" and abs(r["a_over_M"] - 0.9) < 0.01)
    assert m87["cauchy_mass_inflation_faster_than_freefall"] is True
    assert m87["ngEHT_shadow_rel_shift"] < 1.0e-6
    pb = d["part_b_painleve_gullstrand_regularity"]
    assert all(r["pg_det_nonzero_and_smooth_bounce"] and r["max_energy_constraint_drift"] < 1.0e-8 for r in pb["pg_geodesics"])
    pc = d["part_c_regge_wheeler_echo_waveforms"]
    assert pc["negative_control_Rwall0_echo_max"] == 0.0
    assert pc["max_RW_flux_unitarity_err"] < 1.0e-5
    # T5 fix: Boltzmann wall R = exp(-4 pi omega M) (was exp(-4 omega M)).
    import math as _m
    qb = next(s for s in pc["echo_scenarios"] if s["scenario"] == "QCD_cavity_Boltzmann")
    assert abs(qb["R_wall_at_QNM"] - _m.exp(-4.0 * _m.pi * 0.37367)) < 1.0e-12
    assert abs(qb["first_echo_A1_over_A0"] - 2.567e-3) / 2.567e-3 < 1.0e-2
    assert qb["ET_echo_SNR_est"] < 1.0 and qb["LIGO_O5_echo_SNR_est"] < 0.1


def test_frontier60_submm_wh_grb170817_wd_roadmap() -> None:
    d = _check_spec_v2(
        "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit_results.json",
        "nvg_frontier60_submm_whitehole_365ghz_and_wd_discovery_roadmap_audit.py",
    )
    pa = d["part_a_submm_whiteholes_365ghz"]
    assert pa["negative_control_fPBH0_I353_MJy_sr"] == 0.0
    cib01 = next(r for r in pa["diffuse_CIB_bounds"] if abs(r["eta_submm"] - 0.1) < 1e-9)
    assert 0.0 < cib01["f_PBH_max_Planck353_CIB"] < 1.0e-4
    pb = d["part_b_grb170817a_fireball_bound"]
    assert pb["negative_control_eps0_Eiso_erg"] == 0.0
    assert pb["excluded_low_eps_benchmark_1e9"]["excluded_by_GRB170817A_10x_Eiso"] is True
    assert pb["safe_corridor_edge_8e9"]["excluded_by_GRB170817A_10x_Eiso"] is False
    # T5 fix: transient counts use the instantaneous detector coverage (ps flashes), not the survey footprint.
    tr = {r["survey"]: r for r in pa["transient_surveys_at_eta0p1"]}
    assert abs(tr["Planck_HFI_353GHz"]["f_inst_instantaneous_coverage"] - 1.4895e-6) / 1.4895e-6 < 1.0e-3
    assert abs(tr["Planck_HFI_353GHz"]["f_PBH_max_transient_95CL"] - 4.107e-13) / 4.107e-13 < 1.0e-3
    assert abs(tr["SPT_3G_220GHz_equiv"]["f_PBH_max_transient_95CL"] - 1.328e-14) / 1.328e-14 < 1.0e-3
    assert abs(tr["CMB_S4_350GHz"]["f_PBH_max_transient_95CL"] - 2.524e-16) / 2.524e-16 < 1.0e-3
    assert all(r["f_PBH_max_transient_95CL"] > 1.0e2 * r["f_PBH_max_transient_95CL_survey_area_superseded"] for r in tr.values())
    pc = d["part_c_wd_discovery_roadmap"]
    assert pc["negative_control_eps0_Nsig"] == 0.0
    assert pc["negative_control_Ldec0_Pdec"] == 0.0
    assert pc["roadmap_by_mass"]["mWD_350MeV"]["coverage_summary"]["joint_corridor_coverage_fraction"] >= 0.99


def test_frontier61_tokamak_disruption_cuscuton_control() -> None:
    d = _check_spec_v2(
        "nvg_frontier61_tokamak_disruption_cuscuton_control_audit_results.json",
        "nvg_frontier61_tokamak_disruption_cuscuton_control_audit.py",
    )
    pa = d["part_a_disruption_precursor"]
    ng = pa["negative_control_gaussian_AUC"]
    assert 0.42 <= ng["ExcessKurtosis"] <= 0.58 and 0.42 <= ng["RMS"] <= 0.58
    s3_35 = next(r for r in pa["snr_benchmarks"]["SNR_-3dB"]["lead_time_scan"] if abs(r["lead_before_TQ_ms"] - 35.0) < 0.1)
    assert s3_35["KappaSig2_ROC_AUC"] > s3_35["RMS_ROC_AUC"] + 0.15
    pb = d["part_b_vde_elm_cuscuton_control"]
    assert max(v["max_wall_displacement_mm"] for v in pb["negative_control_zero_disturbance"].values()) < 1.0e-12
    assert pb["cuscuton_vs_linear_coil_energy_reduction_x"] > 10.0


def test_frontier62_aneutronic_pb11_and_spin_polarized_dhe3() -> None:
    d = _check_spec_v2(
        "nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit_results.json",
        "nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit.py",
        expect_all_gates=False,
    )
    assert d["status"] == "NO_GO_FRONTIER62_SYNCHROTRON_CLOSES_CLEAN_FUEL_WINDOW"
    assert d["gates"]["G4_clean_fuel_windows_survive_synchrotron_phi0p03_B10T"] is False
    assert d["negative_controls"]["zero_T_pb11_sigmav"] == 0.0
    fb = d["fuel_benchmarks"]
    assert fb["pB11_Nevins_TeTi1p0"]["clears_bremsstrahlung_barrier"] is False
    assert fb["pB11_Putvinski_TeTi0p35"]["clears_bremsstrahlung_barrier"] is True
    assert fb["DHe3_spinpol_TeTi1p0"]["peak_Q_rad"] > fb["DHe3_unpol_TeTi1p0"]["peak_Q_rad"] > 1.0
    # T5 fix: synchrotron coefficient 6.21e-17 W m^3 T^-2 keV^-1 (was 6.21e-22).
    sp = fb["DHe3_spinpol_TeTi1p0"]
    assert abs(sp["P_syn_at_opt_MW_m3"] - 5.922) < 0.01
    assert abs(sp["peak_Q_rad_plus_syn"] - 0.5431) < 1.0e-3
    assert abs(sp["max_Q_rad_plus_syn_over_scan"] - 0.5670) < 1.0e-3 and sp["opt_Ti_keV_rad_plus_syn"] == 85.0
    assert abs(fb["pB11_Putvinski_TeTi0p35"]["max_Q_rad_plus_syn_over_scan"] - 0.2109) < 1.0e-3
    assert not any(v["clears_brem_plus_synchrotron_barrier"] for k, v in fb.items() if k != "DT_baseline_TeTi1p0")


def test_frontier63_smart_bms_linkk_grid_storage_lcos() -> None:
    d = _check_spec_v2(
        "nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit_results.json",
        "nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit.py",
    )
    nc = d["negative_controls"]
    assert nc["zero_plating_std_cycles"] == nc["zero_plating_kk_cycles"]
    cb = d["cycling_benchmarks"]
    assert cb["LFP_LinKK_BMS"]["cycles_to_80pct_SOH"] > 3.0 * cb["LFP_Standard"]["cycles_to_80pct_SOH"]
    assert cb["NaIon_LinKK_BMS"]["cycles_to_80pct_SOH"] > 2.0 * cb["NaIon_Standard"]["cycles_to_80pct_SOH"]
    le = d["lcos_economics"]
    assert le["LFP_LinKK_BMS"]["SolarPlus4h_dispatchable_LCOE_USD_MWh"] < 60.0
    assert le["NaIon_LinKK_BMS"]["SolarPlus4h_dispatchable_LCOE_USD_MWh"] < 60.0


def test_frontier64_hybrid_mucf_thorium_and_isomer_batteries() -> None:
    d = _check_spec_v2(
        "nvg_frontier64_hybrid_muon_catalysis_and_isomer_batteries_audit_results.json",
        "nvg_frontier64_hybrid_muon_catalysis_and_isomer_batteries_audit.py",
    )
    assert d["negative_controls"]["zero_keff_fissions"] == 0.0
    assert d["negative_controls"]["zero_energy_isomer"] == 0.0
    pa = d["part_a_mucf_and_thorium_hybrid"]
    assert pa["pure_5GeV"]["Q_thermal"] < 1.0
    hyb_96 = next(r for r in pa["subcritical_thorium_5GeV_scan"] if abs(r["k_eff"] - 0.96) < 1e-6)
    assert hyb_96["Q_engineering_net"] > 5.0
    th229 = d["part_b_isomer_batteries"][0]
    assert 2.0 < th229["energy_density_MJ_kg"] < 5.0


def test_frontier65_fusion_transmutation_gold_and_isotopes() -> None:
    d = _check_spec_v2(
        "nvg_frontier65_fusion_transmutation_gold_and_isotopes_economics_audit_results.json",
        "nvg_frontier65_fusion_transmutation_gold_and_isotopes_economics_audit.py",
    )
    assert d["negative_controls"]["zero_fhg_yield"] == 0.0
    assert d["part_a_pb_to_au_nogo"]["cost_over_gold_market_ratio"] > 1.0e4
    hg25 = next(r for r in d["part_b_hg198_to_au197_blanket"] if abs(r["f_Hg"] - 0.25) < 1e-6)
    assert hg25["Au197_yield_kg_yr"] > 1000.0
    assert hg25["LCOE_subsidy_USD_MWh"] > 5.0


def test_frontier66_practical_spin_polarized_DHe3_reactor() -> None:
    d = _check_spec_v2(
        "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit_results.json",
        "nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit.py",
        expect_all_gates=False,
    )
    assert d["status"] == "NO_GO_FRONTIER66_RADIATION_EXCEEDS_FUSION_POWER"
    assert d["gates"]["power_balance_radiation_below_charged_fusion_75keV_12T"] is False
    assert d["gates"]["dec_cuts_required_Q_plasma"] is False
    neg = d["negative_controls"]
    assert neg["P0_zero_pol_product"] == 0.0
    assert neg["zero_burn_zero_wall_pol_product"] == 0.0
    assert neg["B_zero_larmor_He3_MHz"] == 0.0
    assert neg["zero_D_ratio_P_fus"] == 0.0
    pa = d["part_a_fuel_supply_and_breeding"]
    assert 60.0 < pa["He3_burn_kg_per_yr"] < 90.0
    assert pa["lunar_regolith_megatonnes_per_yr"] > 5.0
    assert pa["clean_burner_MWth_per_1MWth_breeder_tdecay"] > 4.5
    pc = d["part_c_dec_and_compact_reactors"]
    assert pc["Q_plasma_min_for_Qeng5_DHe3_DEC"] < 15.0
    # T5 fix (corrected F62 synchrotron): radiation is 2.05 x P_fus at 75 keV, 12 T -> Q_plasma <= 0.92.
    assert abs(pc["baseline_75keV_12T_rad_frac_of_Pfus"] - 2.0536) < 1.0e-3
    assert pc["power_balance_feasible"] is False
    assert abs(pc["Q_plasma_max_power_balance"] - 0.9211) < 1.0e-3
    assert not any(r["reachable_by_power_balance"] for r in pc["Q_plasma_curve"])
    assert pc["compact_1GWe_designs"][-1]["LCOE_total_USD_MWh"] < 55.0


def test_frontier67_th229_nuclear_isomer_practical_applications() -> None:
    d = _check_spec_v2(
        "nvg_frontier67_th229_nuclear_isomer_practical_applications_audit_results.json",
        "nvg_frontier67_th229_nuclear_isomer_practical_applications_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_doping_gravimetric_J_kg"] == 0.0
    assert neg["zero_Eiso_nu0_Hz"] == 0.0
    assert neg["zero_Kalpha_dalpha_sensitivity"] == 0.0
    assert neg["zero_doping_QPN_Allan_dev"] == 0.0
    pa = d["part_a_crystal_host_and_energy_reality"]
    assert pa["CaF2_IC_blocked"] is True
    assert 400.0 < pa["CaF2_radiative_half_life_s"] < 500.0
    assert pa["doping_scan"][-1]["ratio_to_Li_ion"] < 0.01
    pb = d["part_b_four_microgram_applications"]
    assert pb["app1_nuclear_clock_geodesy_nav"]["geodesy_height_resolution_mm_at_1e19"] < 1.5
    assert pb["app1_nuclear_clock_geodesy_nav"]["nuclear_chip_100day_range_error_cm"] < 5.0
    assert pb["app4_alpha_and_dark_matter_sensor"]["min_detectable_dalpha_over_alpha_at_1e19"] < 5.0e-23


def test_frontier68_ai_datacenter_negawatts_stack() -> None:
    d = _check_spec_v2(
        "nvg_frontier68_ai_datacenter_negawatts_stack_audit_results.json",
        "nvg_frontier68_ai_datacenter_negawatts_stack_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["no_compression_decode_saved"] == 0.0
    assert neg["zero_stack_campus_GWh_saved"] == 0.0
    assert neg["prefill_only_inf_compression_saved"] == 0.0
    assert neg["fpr_1_false_alarm_dominated_inf_loop"] < 0.0
    ctx32k = next(r for r in d["part_a_inference_decode_roofline"] if r["context_length"] == 32768)
    assert ctx32k["decode_energy_saved_vs_BF16"] > 0.70
    assert ctx32k["decode_energy_saved_vs_FP8"] > 0.40
    assert ctx32k["GPU_count_reduction_vs_FP8"] >= 2.0
    pb = d["part_b_cumulant_failure_negawatts"]
    assert pb["net_training_energy_saved_frac"] > 0.05
    assert pb["net_inference_loop_saved_frac"] > 0.03
    fp8_32k = d["part_c_cluster_and_global_rollup"]["incremental_vs_FP8_32k"]
    assert fp8_32k["campus_100MW_IT"]["GWh_saved_per_yr"] > 250.0
    assert fp8_32k["global_50GW_IT"]["TWh_saved_per_yr"] > 120.0
    assert fp8_32k["global_50GW_IT"]["equivalent_1GWe_plants_avoided"] > 15.0


def test_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz() -> None:
    d = _check_spec_v2(
        "nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit_results.json",
        "nvg_frontier69_ferromagnon_yig_ferrite_haloscope_12p8ghz_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["g_zero_b_a_T"] == 0.0
    assert neg["rho_zero_b_a_T"] == 0.0
    assert neg["V_zero_P_out_W"] == 0.0
    assert neg["Ms_zero_P_out_W"] == 0.0
    pa = d["part_a_axion_wind_and_calibration"]
    assert 12.7 < pa["f_theta_GHz"] < 12.9
    assert 0.40 < pa["tuning_B0_tesla"] < 0.50
    mats = {r["material"]: r for r in d["part_b_ferrite_material_comparison"]}
    assert mats["Polycrystal_YIG"]["P_out_practical_DFSZ_W"] > 2.0 * mats["SingleCrystal_YIG"]["P_out_practical_DFSZ_W"]
    assert mats["Power_MnZn_Ferrite_NOGO"]["eddy_safe_for_bulk"] is False
    pc = d["part_c_receiver_tiers_and_bounds"]
    tiers = pc["Polycrystal_YIG_1L"]["tiers"]
    assert tiers[1]["g_aee_min_SNR5"] < pc["quax_published_g_aee_bound"]
    assert tiers[3]["g_aee_min_SNR5"] < pc["white_dwarf_g_aee_bound"]
    assert pc["poly_YIG_liters_needed_for_DFSZ_100h_SPD"] > 500.0

