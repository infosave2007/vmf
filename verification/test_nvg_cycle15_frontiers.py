"""Regression test suite for Cycle 15 Frontiers 75-79 (strict SPEC-v2 zero-evidence)."""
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


def test_frontier75_haloscope_halbach_tmatrix_sidereal() -> None:
    d = _check_spec_v2(
        "nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit_results.json",
        "nvg_frontier75_haloscope_halbach_tmatrix_sidereal_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_Br_halbach_field_T"] == 0.0
    assert abs(neg["thin_slab_S21_power"] - 1.0) < 1.0e-9
    assert neg["isotropic_sphere_sidereal_contrast"] < 1.0e-12
    pa = d["part_a_halbach_cryo"]
    assert pa["cryo_magnet_materials"]["Sm2Co17"]["T_SRT_K"] is None
    assert pa["cryo_magnet_materials"]["NdFeB_N52"]["srt_fractional_drop"] > 0.10
    pb = d["part_b_tmatrix_mc_tolerances"]
    assert pb["arch3_slotted_67cell_combiner_PolyYIG"]["baseline"]["coherent_stack_form_factor"] > 0.70
    assert pb["arch3_slotted_67cell_combiner_PolyYIG"]["max_sigma_d_mm_90pct_retention"] >= 0.05
    pc = d["part_c_sidereal_annual_modulation"]
    assert pc["LiZn_horizontal_East"]["sidereal_contrast_frac"] > 0.30
    assert 0.05 < pc["LiZn_annual_June_vs_Dec"]["annual_mean_contrast_frac"] < 0.25


def test_frontier76_sn_chain_hfb_gmb_and_3p2_cas_a() -> None:
    d = _check_spec_v2(
        "nvg_frontier76_hfb_sn_chain_gmb_and_3p2_cas_a_audit_results.json",
        "nvg_frontier76_hfb_sn_chain_gmb_and_3p2_cas_a_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_G_Sn124_gap_MeV"] == 0.0
    assert neg["Sn132_magic_closure_gap_MeV"] == 0.0
    assert neg["zero_GP_3P2_gap_MeV"] == 0.0
    pa = d["part_a_sn_chain_hfb_gmb"]
    assert pa["rms_error_open_shells_bare_MeV"] < 0.45
    assert pa["rms_error_open_shells_GMB_MeV"] > pa["rms_error_open_shells_bare_MeV"]
    pb = d["part_b_3p2_cas_a_cooling"]
    assert 2.0e8 <= pb["Tc_max_uncoupled_K"] <= 6.0e8
    assert 4.0e8 <= pb["Tc_max_coupled_eff_K"] <= 1.2e9
    assert pb["peak_Q_PBF_over_mUrca_at_CasA_Tcore"] > 2.0


def test_frontier77_pulsar_glitches_nuclear_pasta_rsf() -> None:
    d = _check_spec_v2(
        "nvg_frontier77_pulsar_glitches_nuclear_pasta_rsf_audit_results.json",
        "nvg_frontier77_pulsar_glitches_nuclear_pasta_rsf_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_G_pinning_delta_MeV"] == 0.0
    assert neg["zero_mu_sh_f_i_Hz"] == 0.0
    assert neg["zero_mu_sh_L_RSF_erg_s"] == 0.0
    pa = d["part_a_pasta_and_cw_mountains"]
    assert 0.20 < pa["u_transitions"]["spheres_to_rods"] < 0.23
    assert 0.34 < pa["u_transitions"]["rods_to_slabs"] < 0.37
    pb = d["part_b_vela_glitches_pinning"]
    assert pb["bare_crust_explains_Vela"] is True
    assert pb["entrained_crust_alone_explains_Vela"] is False
    pc = d["part_c_resonant_shattering_flares"]
    assert 80.0 <= pc["f_interface_Hz"] <= 300.0
    assert 0.5 <= pc["precursor_lead_time_before_merger_s"] <= 15.0


def test_frontier78_multiband_at2017gfo_viewing_angle_cocoon() -> None:
    d = _check_spec_v2(
        "nvg_frontier78_multiband_at2017gfo_viewing_angle_cocoon_audit_results.json",
        "nvg_frontier78_multiband_at2017gfo_viewing_angle_cocoon_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_ejecta_2comp_erg_s"] == 0.0
    assert neg["zero_cocoon_erg_s"] == 0.0
    assert abs(neg["planck_stefan_boltzmann_quadrature_ratio"] - 1.0) < 1.0e-3
    assert d["bolometric_3component_closure"]["factor_at_0p5d"] < 1.60
    assert d["bolometric_3component_closure"]["max_factor_0p5_to_10d"] <= 2.50
    assert d["multiband_grizJHK_photometry"]["rms_AB_mag_residual"] <= 0.85
    assert d["viewing_angle_diagnostic_1p5d"]["delta_g_minus_K_reddening_mag"] > 0.35


def test_frontier79_meissner_dp_and_unitary_li6() -> None:
    d = _check_spec_v2(
        "nvg_frontier79_laserless_meissner_dp_and_unitary_li6_audit_results.json",
        "nvg_frontier79_laserless_meissner_dp_and_unitary_li6_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_laser_recoil_Hz"] == 0.0
    assert neg["zero_G_DP_1um_Nb_Hz"] == 0.0
    assert neg["zero_sigma_johnson_Hz"] == 0.0
    pa = d["part_a_laserless_meissner_dp_protocol"]
    assert pa["optical_tweezer_no_go"]["blind_factor_vs_DP_1um_diamond"] > 1.0e7
    nb = next(r for r in pa["freefall_protocols"] if "Nb_Meissner" in r["name"])
    assert nb["SNR_DP"] > 20.0
    pb = d["part_b_unitary_li6_crossover_benchmark"]
    assert abs(pb["unitary_separable_xi_MF"] - pb["analytical_BCS_Leggett_xi"]) / pb["analytical_BCS_Leggett_xi"] < 0.01
    assert abs(pb["unitary_separable_Delta_over_EF"] - pb["analytical_BCS_Leggett_Delta_over_EF"]) / pb["analytical_BCS_Leggett_Delta_over_EF"] < 0.01
