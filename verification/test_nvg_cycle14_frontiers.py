"""Regression test suite for Cycle 14 Frontiers 70-74 (strict SPEC-v2 zero-evidence)."""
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


def test_frontier70_induced_gravity_g_eff_w() -> None:
    d = _check_spec_v2(
        "nvg_frontier70_induced_gravity_g_eff_w_audit_results.json",
        "nvg_frontier70_induced_gravity_g_eff_w_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["xi_zero_f_ind"] == 0.0
    assert abs(neg["xi_zero_G_eff_over_GN"] - 1.0) < 1.0e-12
    pa = d["part_a_hierarchy_and_screening"]
    assert pa["xi_pure_W_induced"] > 1.0e36
    assert pa["r_50um_over_lambda_W"] > 1.0e11
    assert 0.995 < pa["Bridge8_W_over_W0_band"][0] <= 1.0
    pb = d["part_b_bridge8_neutron_star_G_eff_scan"]
    assert 0.01 < pb["f_chiral_max_J0740_2p01Msun"] < 0.15
    assert pb["chiral_Meff_branch_scan"][-1]["M_max_Msun"] < 1.40


def test_frontier71_ferrite_haloscope_3d_phased_array() -> None:
    d = _check_spec_v2(
        "nvg_frontier71_ferrite_haloscope_3d_phased_array_audit_results.json",
        "nvg_frontier71_ferrite_haloscope_3d_phased_array_audit.py",
    )
    neg = d["negative_controls"]
    assert abs(neg["thin_slab_limit_form_factor"] - 1.0) < 1.0e-12
    pa = d["part_a_3d_phase_cancellation_vs_slab_array"]["Polycrystal_YIG"]
    assert 5.5 < pa["lambda_eff_mm"] < 6.5
    assert pa["monolith_100mm_1D_envelope_bound"] < 1.0e-3
    assert pa["phased_slab_configs"][0]["coherent_1D_form_factor"] > 0.80
    pb = d["part_b_kittel_demagnetizing_and_llg_trace"]
    assert 0.34 < pb["Polycrystal_YIG"]["Tangential_InPlane_Slab_Nx1"]["B_ext_required_T"] < 0.36
    assert 0.27 < pb["Microwave_LiZn_NiZn"]["Tangential_InPlane_Slab_Nx1"]["B_ext_required_T"] < 0.295
    assert d["part_c_cryo_linewidth_and_debye_cooldown"]["cooldown_1L_polyYIG_5p17kg"]["cooldown_time_4K_to_20mK_hr_at_400uW"] < 1.0


def test_frontier72_ab_initio_pairing_gw170817_kilonova() -> None:
    d = _check_spec_v2(
        "nvg_frontier72_ab_initio_pairing_and_gw170817_kilonova_audit_results.json",
        "nvg_frontier72_ab_initio_pairing_and_gw170817_kilonova_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["zero_G_bcs_gap_MeV"] == 0.0
    assert neg["zero_ejecta_kilonova_erg_s"] == 0.0
    pa = d["part_a_ab_initio_1S0_pairing"]
    assert abs(pa["a_nn_reproduced_fm"] + 18.9) < 1.0e-5
    assert abs(pa["r_0_reproduced_fm"] - 2.75) < 1.0e-5
    assert 2.0 <= pa["peak_Delta_free_mass_MeV"] <= 3.5
    pb = d["part_b_bridge8_gw170817_kilonova"]
    assert pb["max_factor_deviation_1d_to_10d"] <= 2.5
    assert pb["max_factor_deviation_0p5d_to_10d"] <= 3.5


def test_frontier73_kerr_airbag_bhex_photon_ring_qnm() -> None:
    d = _check_spec_v2(
        "nvg_frontier73_kerr_airbag_bhex_photon_ring_qnm_audit_results.json",
        "nvg_frontier73_kerr_airbag_bhex_photon_ring_qnm_audit.py",
    )
    sc = d["negative_controls_schwarzschild"]
    assert sc["D_shadow_rel_err"] < 1.0e-9
    assert sc["gamma_lyap_rel_err"] < 1.0e-9
    assert sc["dt_ring_rel_err"] < 1.0e-9
    pb = d["part_b_bhex_et_horizon_scale_thresholds"]
    assert pb["M87_physical_ell_over_M"] < 1.0e-9
    assert pb["max_gated_airbag_dD_up_to_beta0p60_chi0p5"] < 1.0e-3
    assert 0.20 < pb["unscreened_hayward_beta_min_BHEX_1pct_D_chi0p5"] < 0.60
    assert 0.20 < pb["unscreened_hayward_beta_min_BHEX_5pct_lyapunov_chi0p5"] < 0.60
    assert 0.20 < pb["unscreened_hayward_beta_min_ET_2pct_eikonal_QNM_chi0p5"] < 0.60


def test_frontier74_levitated_nanosphere_dp_csl_nvg() -> None:
    d = _check_spec_v2(
        "nvg_frontier74_levitated_nanosphere_collapse_dp_csl_nvg_audit_results.json",
        "nvg_frontier74_levitated_nanosphere_collapse_dp_csl_nvg_audit.py",
    )
    neg = d["negative_controls"]
    assert neg["dp_zero_G_Hz"] == 0.0
    assert neg["dp_zero_dx_Hz"] == 0.0
    assert neg["gas_zero_P_Hz"] == 0.0
    assert neg["bb_zero_T_Hz"] == 0.0
    pb = d["part_b_discrimination_and_honest_verdict"]
    assert pb["interferometer_flight_over_tau_theta_bare"] > 1.0e10
    assert len(pb["dp_observable_windows"]) >= 2
