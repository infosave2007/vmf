#!/usr/bin/env python3
"""Regression tests for NVG Cycle 22 (Frontiers 112-117: New Physics Frontiers)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    return False


def _load_and_check_spec_v2(script_name: str, json_name: str, expected_frontier_id: str) -> dict[str, Any]:
    script_path = HERE / script_name
    json_path = HERE / json_name
    assert script_path.is_file(), f"Missing script: {script_path}"
    assert json_path.is_file(), f"Missing JSON artifact: {json_path}"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["frontier_id"] == expected_frontier_id
    assert payload["evidence_weight"] == 0.0
    assert payload["observed_likelihood"] is None
    assert payload["source_sha256"] == hashlib.sha256(script_path.read_bytes()).hexdigest()
    assert _finite_tree(payload), f"Non-finite values in {json_name}"
    gates = payload["gates"]
    assert gates["all_gates_passed"] is True
    assert all(bool(v) for k, v in gates.items() if k != "all_gates_passed")
    return payload


def test_frontier112_microquasar_hfqpo_isco_eht() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier112_microquasar_hfqpo_isco_eht_kerr_hayward_audit.py",
        "nvg_frontier112_microquasar_hfqpo_isco_eht_kerr_hayward_audit_results.json",
        "FRONTIER112_MICROQUASAR_HFQPO_ISCO_EHT",
    )
    nc = d["negative_controls"]
    assert abs(nc["Schwarzschild_ISCO_num"] - 6.0) < 1.0e-6
    assert abs(nc["Kerr_a0p90_ISCO_num"] - nc["Kerr_a0p90_ISCO_BPT"]) < 1.0e-6
    by_name = {r["name"]: r for r in d["targets"]}
    assert abs(by_name["EHT_M87star"]["rel_shift_r_ISCO"]) < 1.0e-18
    assert abs(by_name["EHT_SgrAstar"]["rel_shift_r_ISCO"]) < 1.0e-11
    assert by_name["GRS_1915_105"]["rel_shift_nu_32"] > 0.01
    assert by_name["GW230529_SpinLifted_Remnant"]["rel_shift_nu_32"] > 0.5


def test_frontier113_stellar_cooling_wd_trgb_hb_axion() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier113_stellar_cooling_wd_trgb_hb_53uev_axion_audit.py",
        "nvg_frontier113_stellar_cooling_wd_trgb_hb_53uev_axion_audit_results.json",
        "FRONTIER113_STELLAR_COOLING_WD_TRGB_HB_AXION",
    )
    assert all(r["passes_HB"] and r["passes_TRGB_and_WD"] for r in d["dfsz1_tan_beta_scan"])
    max_gae = max(r["g_ae"] for r in d["dfsz1_tan_beta_scan"])
    assert max_gae < d["bounds"]["WD_hint_g_ae"] / 50.0


def test_frontier114_neutron_anomaly_bl3_lanl_nnbar() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier114_neutron_bottle_beam_bl3_lanl_nnbar_audit.py",
        "nvg_frontier114_neutron_bottle_beam_bl3_lanl_nnbar_audit_results.json",
        "FRONTIER114_NEUTRON_ANOMALY_BL3_LANL_NNBAR",
    )
    nc = d["negative_controls"]
    assert nc["closed_mchi_br"] == 0.0 and nc["zero_mixing_br"] == 0.0
    k = d["kinematics_938p5MeV"]
    assert k["m_chi_MeV"] > k["Be9_stability_floor_MeV"]
    assert 1.0 < k["E_gamma_mono_MeV"] < 1.1
    cv = d["channel_verdicts"]
    assert cv["n_to_chi_gamma_LANL_excluded_at_1pct"] is True
    assert cv["n_to_chi_ee_via_WD_virtual_BR"] < 1.0e-16
    assert cv["BL3_significance_on_1p15pct_BR"] > 10.0


def test_frontier115_qgp_shear_bulk_viscosity_kss_v2() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier115_qgp_shear_bulk_viscosity_kss_elliptic_flow_audit.py",
        "nvg_frontier115_qgp_shear_bulk_viscosity_kss_elliptic_flow_audit_results.json",
        "FRONTIER115_QGP_SHEAR_BULK_VISCOSITY_V2",
    )
    assert d["negative_controls"]["conformal_zeta_over_s"] == 0.0
    assert d["negative_controls"]["zero_visc_v2_ratio"] == 1.0
    kss = d["KSS_bound_1_over_4pi"]
    assert all(r["eta_over_s"] >= kss for r in d["temperature_scan"])
    assert max(r["zeta_over_s"] for r in d["temperature_scan"]) > 0.10
    assert d["chi2_v2_3bins"] < 3.0


def test_frontier116_lhc_upc_gluex_photoproduction_wd() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier116_lhc_upc_gluex_photoproduction_wd_audit.py",
        "nvg_frontier116_lhc_upc_gluex_photoproduction_wd_audit_results.json",
        "FRONTIER116_LHC_UPC_GLUEX_PHOTOPRODUCTION_WD",
    )
    assert d["landau_yang_on_shell_gamma_gamma_to_WD"] == 0.0
    assert all(r["N_signal_e+e-"] == 0.0 for r in d["negative_control_zero_eps"])
    assert all(r["epsilon_3sigma_prompt_floor"] > 1.0e-4 for r in d["photoproduction_benchmarks_eps1e8"])
    assert all(r["N_signal_e+e-"] < 0.01 for r in d["photoproduction_benchmarks_eps1e8"])


def test_frontier117_21cm_lya_forest_dark_sector() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier117_21cm_lya_forest_dark_sector_small_scale_audit.py",
        "nvg_frontier117_21cm_lya_forest_dark_sector_small_scale_audit_results.json",
        "FRONTIER117_21CM_LYA_FOREST_DARK_SECTOR",
    )
    assert d["negative_control_CDM"]["M_half_Msun"] == 0.0
    assert d["positive_control_1MeV_mediator"]["k_half_h_Mpc"] < d["Lya_half_mode_bound_h_Mpc"]
    assert d["nvg_350MeV_eps1e8"]["k_half_h_Mpc"] > 4000.0
    assert d["nvg_150MeV_eps1e8"]["k_half_h_Mpc"] > 4000.0
    assert d["max_21cm_deviation_mK"] < 1.0e-4
