#!/usr/bin/env python3
"""Regression tests for NVG Cycle 20 (Frontiers 102-106)."""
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


def test_frontier102_na60_sps_thermal_dimuons() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier102_na60_sps_thermal_dimuons_pt_slope_audit.py",
        "nvg_frontier102_na60_sps_thermal_dimuons_pt_slope_audit_results.json",
        "FRONTIER102_NA60_SPS_THERMAL_DIMUONS",
    )
    assert abs(d["lmr_rho_pole_comparison"]["NVG_ArchA"]["in_medium_pole_peak_MeV"] - 790.0) < 1.0e-6
    assert d["lmr_rho_pole_comparison"]["BrownRho_control"]["in_medium_pole_peak_MeV"] < 620.0
    assert abs(d["imr_thermal_mass_slope"]["z_score"]) < 0.5
    assert d["pt_slope_teff_5bins"]["chi2_per_dof"] < 1.5
    assert d["negative_controls"]["hadronic_only_no_QGP"]["chi2_5bins"] > 200.0


def test_frontier103_nicer_2024_2025_j0437_j0614_bayes() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier103_nicer_2024_2025_j0437_j0614_dark_core_bayes_audit.py",
        "nvg_frontier103_nicer_2024_2025_j0437_j0614_dark_core_bayes_audit_results.json",
        "FRONTIER103_NICER_2024_2025_DARK_CORE_BAYES",
    )
    assert d["negative_controls"]["inflated_err_1e6_chi2"] < 1.0e-9
    assert d["best_viable_model"] == "Bridge8Soft_Delta1232_pure_vis"
    mods = d["models"]
    assert mods["Bridge8Soft_Delta1232_pure_vis"]["delta_lnB_vs_b5"] > 2.0
    assert mods["Frozen_DarkHalo_GD3000_f2pct"]["delta_lnB_vs_b5"] > 1.8
    assert mods["Compact_DarkCore_GD0_f10pct"]["M_max_Msun"] < 1.85


def test_frontier104_belle2_na62_muon_g2_flavor_portal() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier104_belle2_na62_muon_g2_flavor_portal_audit.py",
        "nvg_frontier104_belle2_na62_muon_g2_flavor_portal_audit_results.json",
        "FRONTIER104_BELLE2_NA62_MUON_G2_FLAVOR",
    )
    assert d["negative_controls"]["eps0_delta_a_mu"] == 0.0
    assert all(r["NA62_safe"] for r in d["wd_flavor_g2_grid"])
    b2 = d["belle2_b_to_k_chi_chibar"]
    assert 6000.0 < b2["Lambda_bschi_match_GeV"] < 8500.0
    assert 3.5 < b2["q2_min_GeV2"] < 3.6
    assert 6.0 < b2["q2_peak_GeV2"] < 7.0


def test_frontier105_kerr_hayward_ergoregion_stability() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier105_kerr_hayward_ergoregion_stability_reflectivity_bound_audit.py",
        "nvg_frontier105_kerr_hayward_ergoregion_stability_reflectivity_bound_audit_results.json",
        "FRONTIER105_KERR_HAYWARD_ERGOREGION_STABILITY",
    )
    assert d["subcritical_control_1p50Msun_a0p88"]["has_ergoregion"] is False
    r088 = next(r for r in d["spin_scan_4p80Msun"] if abs(r["a_over_M"] - 0.88) < 1.0e-6)
    assert r088["max_wronskian_rel_err"] < 1.0e-12
    assert r088["stable_with_R0p85"] is True
    assert r088["R_max_ergo_safe_grav"] > 0.90
    clk = d["clock_sensitivity_across_safe_R"]
    assert clk["R_0.85"]["CE_40km"]["blind_incoherent_K1_optDcut_Nt1000_yrs"] < 3.5
    assert clk["R_0.60"]["CE_40km"]["blind_incoherent_K1_optDcut_Nt1000_yrs"] > 20.0


def test_frontier106_she_rmf_coulomb_exchange_5reactions() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier106_she_rmf_coulomb_exchange_z119_120_5reactions_audit.py",
        "nvg_frontier106_she_rmf_coulomb_exchange_z119_120_5reactions_audit_results.json",
        "FRONTIER106_SHE_RMF_COULOMB_EXCHANGE_5REACTIONS",
    )
    cal = d["calibration_18_nuclei"]
    assert cal["RMS_all18_MeV"] < 0.60
    assert abs(cal["bias_all18_MeV"]) < 0.06
    assert cal["RMS_heldout_N_ge_175_MeV"] < 0.80
    rx = d["five_reactions_Z119_Z120"]
    assert rx["LBNL_50Ti_249Cf_Z120"]["peak_sigma_opt_fb"] > 100.0
    assert rx["JINR_GSI_54Cr_243Am_Z119"]["peak_sigma_opt_fb"] > rx["RIKEN_51V_248Cm_Z119"]["peak_sigma_opt_fb"]
