"""Regression test suite for Cycle 11 Frontiers 27-29 (strict SPEC-v2 zero-evidence)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))


def _check_spec_v2(path: Path) -> dict:
    assert path.is_file(), f"Missing artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    assert data["gates"]["all_gates_passed"] is True, f"{path.name} failed gates: {data['gates']}"
    return data


def test_frontier27_h0_early_cuscuton_joint_closure() -> None:
    d = _check_spec_v2(VER / "nvg_frontier27_h0_early_cuscuton_joint_closure_results.json")
    assert d["cuscuton_no_ghost_audit"]["identity_exact"] is True
    assert d["cuscuton_no_ghost_audit"]["max_identity_residual"] < 1.0e-14

    lcdm = d["lcdm_baseline"]
    win = d["joint_nvg_closure_winner"]
    neg = d["negative_controls"]

    assert abs(neg["zero_ede_control"]["H0_km_s_Mpc"] - lcdm["H0_km_s_Mpc"]) < 1.0e-4
    assert neg["standard_scalar_ede_without_drag"]["S8"] > 0.84
    assert lcdm["tension_vs_SH0ES_sigma"] > 5.0
    assert 70.5 < win["H0_km_s_Mpc"] < 74.5
    assert win["tension_vs_SH0ES_sigma"] < 2.0
    assert win["DESI_DR2_BAO_chi2"] < lcdm["DESI_DR2_BAO_chi2"]
    assert abs(win["S8"] - 0.785) < 1.0e-3


def test_frontier28_muon_g2_and_neutron_lifetime_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier28_muon_g2_neutron_lifetime_audit_results.json")
    pa = d["part_a_muon_g2_audit"]
    assert 660.0 < pa["vmd_pqcd_HVP_e10"] < 750.0
    th = pa["theta_52p9ueV_honest_null"]
    assert th["zero_coupling_control_e10"] == 0.0
    assert th["abs_delta_a_mu_theta"] < 1.0e-18
    assert th["explains_FNAL_BMW_anomaly"] is False

    pb = d["part_b_neutron_lifetime_and_ns_tov"]
    assert pb["anomaly_targets"]["Be9_stable_and_n_decay_open"] is True
    assert 0.008 < pb["anomaly_targets"]["required_Br_dark"] < 0.015
    assert pb["pure_nvg_control_no_chi"]["M_max_Msun"] > 2.02
    assert pb["free_chi_negative_control"]["M_max_Msun"] < 0.85
    assert pb["W_locked_eta1p20"]["M_max_Msun"] >= 2.02
    assert pb["min_eta_chi_for_2Msun"] is not None


def test_frontier29_o3_baryogenesis_cp_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier29_o3_baryogenesis_cp_audit_results.json")
    au = d["baryogenesis_audit"]
    neg = au["negative_controls"]
    assert neg["zero_CP_violation_eta_B"] == 0.0
    assert neg["sm_ew_sphaleron_boltzmann_factor"] == 0.0

    dim9 = au["dim9_deltaB2_honest_null"]
    assert dim9["viable_at_210p65MeV"] is False
    assert dim9["at_300TeV"]["eta_B_upper_estimate"] < 1.0e-40

    bench = au["o3_glueball_mesogenesis"]["benchmark_5pct_excitation"]
    assert abs(bench["eta_B_reproduced"] - 6.12e-10) < 1.0e-15
    assert 1.0e-9 < bench["required_Br_times_eps_CP"] < 1.0e-6


def test_frontier27b_camb_boltzmann_tt_te_damping_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier27b_camb_boltzmann_tt_te_damping_audit_results.json")
    lag = d["extended_cuscuton_lagrangian_audit"]
    assert lag["ghost_free_and_early_causal"] is True
    assert lag["max_pure_cuscuton_identity_residual"] < 1.0e-14
    assert 1.0 / 3.0 < lag["cs2_early_at_Xc"] <= 1.0
    assert lag["cs2_late_at_1e_8_Xc"] > 10.0

    lcdm = d["lcdm_baseline"]
    zero = d["zero_ede_control"]
    assert abs(zero["H0_km_s_Mpc"] - lcdm["H0_km_s_Mpc"]) < 1.0e-2
    assert abs(zero["delta_chi2_vs_lcdm"]["dchi2_tot"]) < 0.1

    neg = d["negative_controls"]
    assert neg["slow_clustering_cs2_0p1"]["delta_chi2_vs_lcdm"]["dchi2_tot"] > 500.0
    assert neg["pure_early_ppf_honest_restriction"]["delta_chi2_vs_lcdm"]["dchi2_tot"] > 25.0
    assert neg["standard_scalar_ede_early_quintessence"]["S8_raw_CAMB"] > 0.85
    assert neg["standard_scalar_ede_early_quintessence"]["DESI_DR2_BAO_chi2"] > lcdm["DESI_DR2_BAO_chi2"]

    win = d["winner_extended_acoustic_cuscuton_cs2_0p85"]
    wd = win["delta_chi2_vs_lcdm"]
    assert win["H0_km_s_Mpc"] > 71.5
    assert win["tension_vs_SH0ES_sigma"] < 1.5
    assert wd["dchi2_tot"] < 5.0
    assert wd["dchi2_silk_damp_1000_2500"] < 1.0
    assert win["DESI_DR2_BAO_chi2"] < lcdm["DESI_DR2_BAO_chi2"]
    assert win["S8_raw_CAMB"] < lcdm["S8_raw_CAMB"]
    assert abs(win["S8_with_PBH_drag"] - 0.785) < 1.0e-3


def test_frontier27c_plik_lite_lensing_desi_dr2_mcmc_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier27c_plik_lite_lensing_desi_dr2_mcmc_audit_results.json")
    assert d["plik_lite_v22_bit_exact_check"]["bit_exact_passed"] is True
    assert d["plik_lite_v22_bit_exact_check"]["abs_diff"] < 1.0e-11
    assert (ROOT / "verification" / "fig_frontier27c_plik_desi_mcmc_contours.png").is_file()

    models = d["models"]
    lcdm_nosh = models["LCDM_noSH0ES"]
    lcdm_sh = models["LCDM_plusSH0ES"]
    nvg_sh = models["NVG_plusSH0ES"]
    ede_sh = models["Rival_ScalarEDE_plusSH0ES"]
    ppf_neg = models["NegCtrl_PureEarlyPPF_cs2_inf"]

    assert 67.5 < lcdm_nosh["H0"] < 68.8
    assert lcdm_sh["tension_vs_SH0ES_sigma"] > 4.0
    assert ppf_neg["chi2_breakdown"]["plik_lite_613_plus_lowlTT"] - lcdm_nosh["chi2_breakdown"]["plik_lite_613_plus_lowlTT"] > 20.0
    assert ede_sh["S8_raw_CAMB"] > lcdm_nosh["S8_raw_CAMB"] + 0.010

    comp = d["model_comparison"]["NVG_vs_LCDM_plusSH0ES"]
    assert nvg_sh["H0"] > 70.8
    assert nvg_sh["tension_vs_SH0ES_sigma"] < 2.2
    assert comp["delta_chi2"] < -12.0
    assert comp["delta_AIC_dk3_free_f_zc_cs2"] < -6.0
    assert nvg_sh["chi2_breakdown"]["desi_dr2_13"] < lcdm_nosh["chi2_breakdown"]["desi_dr2_13"]

    mcmc_nvg = d["mcmc"]["NVG_plusSH0ES"]
    assert mcmc_nvg["total_posterior_samples"] >= 500
    assert 0.10 <= mcmc_nvg["mean_acceptance_rate"] <= 0.65
    assert mcmc_nvg["gelman_rubin_Rhat"]["H0"] < 1.15
    assert mcmc_nvg["posteriors"]["H0"]["mean"] > 70.5

    lens_pbh = d["planck_lensing_pbh_drag_audit"]["modes"]
    assert lens_pbh["early_1_minus_a"]["delta_chi2_lensing_vs_nodrag"] > 1.5
    assert abs(lens_pbh["late_halo_a3"]["delta_chi2_lensing_vs_nodrag"]) < 0.8
    assert abs(lens_pbh["late_halo_a3"]["S8_closed"] - 0.785) < 1.0e-3


def test_frontier27d_act_dr6_pantheon_ricci_trigger_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit_results.json")
    refs = d["reference_checks"]
    assert refs["plik_lite_v22_bit_exact"]["bit_exact_passed"] is True
    assert refs["act_dr6_v1_official_ref"]["reference_passed"] is True
    assert refs["pantheon_plus_n_sne_raw"] == 1590
    assert refs["pantheon_plus_40bin_dchi2_fidelity"] < 0.25
    assert (VER / "fig_frontier27d_act_dr6_ricci_trigger.png").is_file()

    rt = d["ricci_trigger_audit"]
    neg_r = rt["negative_control_xi_0"]
    nat_r = rt["natural_xi_triggered"]
    assert neg_r["xi"] == 0.0
    assert neg_r["phi_z1000_over_init"] > 0.85
    assert neg_r["f_at_z100"] > 0.50
    assert 0.65 < nat_r["z_peak_over_z_eq"] < 1.65
    assert nat_r["f_peak"] > 0.04
    assert nat_r["f_at_z100"] < 0.005

    comp = d["model_comparison"]
    models = d["models"]
    assert comp["PureEarlyPPF_vs_LCDM_plusSH0ES"]["delta_pact_only"] > 25.0
    assert models["Rival_ScalarEDE_plusSH0ES"]["S8_raw_CAMB"] > models["LCDM_noSH0ES"]["S8_raw_CAMB"] + 0.010

    win = models["NVG_Ricci_plusSH0ES"]
    c27 = comp["NVG_Ricci_vs_LCDM_plusSH0ES"]
    assert win["H0"] > 70.5
    assert win["tension_vs_SH0ES_sigma"] < 2.5
    assert c27["delta_chi2"] < -14.0
    assert c27["delta_AIC_dk1_ricci_v0"] < -12.0
    assert c27["delta_act_dr6_v1"] <= 2.0
    assert c27["delta_5datasets_no_shoes_at_winner"] <= 4.0


def test_frontier27d_cobaya_plugin_and_yaml() -> None:
    import nvg_cobaya_ricci_cuscuton_theory as cobaya_nvg

    st = cobaya_nvg.run_self_test()
    assert st["self_test_passed"] is True
    yaml_path = VER / "cobaya_nvg_frontier27d_overnight_100k.yaml"
    assert yaml_path.is_file()
    yaml_text = yaml_path.read_text(encoding="utf-8")
    for token in (
        "NVGRicciCuscutonCAMB",
        "act_dr6_cmbonly.PlanckActCut",
        "act_dr6_cmbonly.ACTDR6CMBonly",
        "NVGDesiDR2Likelihood",
        "sn.pantheonplus",
        "max_samples: 100000",
    ):
        assert token in yaml_text


def test_frontier27e_dim6_scale_and_s8_triprobe_audit() -> None:
    d = _check_spec_v2(VER / "nvg_frontier27e_dim6_scale_and_s8_triprobe_audit_results.json")
    assert (VER / "fig_frontier27e_dim6_scale_and_s8_triprobe.png").is_file()

    pa = d["part_a_dim6_scale"]
    assert 0.30 < pa["V_dim6_base_quarter_eV"] < 1.00
    assert pa["neutrino_kick_negative_control"]["fails_pre_recombination_rd_shift"] is True

    w2 = pa["fixed_c6_models"]["c6_2pi_one_loop"]
    comp = pa["zero_param_2pi_comparison"]
    assert w2["extra_cosmological_params_vs_lcdm"] == 0
    assert w2["H0"] > 70.5
    assert w2["tension_vs_SH0ES_sigma"] < 2.5
    assert comp["delta_chi2_vs_LCDM_plusSH0ES"] < -12.0
    assert comp["delta_AIC_dk0"] == comp["delta_chi2_vs_LCDM_plusSH0ES"]
    assert comp["delta_act_dr6_v1"] <= 2.5

    ms = d["part_b_s8_triprobe"]["modes"]
    assert ms["neg_early_1_minus_a"]["delta_chi2_lensing"] > 15.0
    assert ms["neg_abrupt_a3_0785"]["delta_chi2_rsd"] > 4.5
    assert ms["neg_cov_ode_0785"]["delta_chi2_rsd"] > 4.5
    assert ms["neg_ps_fcoll_0785"]["delta_chi2_rsd"] > 4.5

    assert ms["win_cov_ode_0805"]["delta_chi2_lensing"] < 1.5
    assert ms["win_cov_ode_0805"]["delta_chi2_rsd"] < 1.5
    assert ms["win_joint_cov_plus_halo"]["delta_chi2_lensing"] < 1.5
    assert ms["win_joint_cov_plus_halo"]["delta_chi2_rsd"] < 1.5
    assert abs(ms["win_joint_cov_plus_halo"]["S8_cosmic_shear_WL"] - 0.785) < 1.0e-3
    assert ms["win_pure_halo_nl"]["delta_chi2_lensing"] < 1.5
    assert abs(ms["win_pure_halo_nl"]["delta_chi2_rsd"]) < 1.0e-9
