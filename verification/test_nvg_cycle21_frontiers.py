#!/usr/bin/env python3
"""Regression tests for NVG Cycle 21 (Frontiers 107-111)."""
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


def test_frontier107_star_phi_spin_alignment_and_bell() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier107_star_phi_spin_alignment_hepdata_bell_audit.py",
        "nvg_frontier107_star_phi_spin_alignment_hepdata_bell_audit_results.json",
        "FRONTIER107_STAR_PHI_SPIN_ALIGNMENT_BELL",
    )
    assert d["negative_controls"]["zero_fluctuation_max_dev"] < 1.0e-12
    assert d["negative_controls"]["zero_coupling_max_dev"] < 1.0e-12
    bes = d["bes_average_comparison"]
    assert abs(bes["z_NVG_phi"]) < 1.0
    assert abs(bes["z_NVG_Kstar0"]) < 1.0
    assert bes["chi2_NVG_joint"] < 1.0 and bes["chi2_null_joint"] > 50.0
    r200 = next(r for r in d["energy_scan"] if r["sqrt_s_NN_GeV"] == 200.0)
    r11 = next(r for r in d["energy_scan"] if r["sqrt_s_NN_GeV"] == 11.5)
    assert r200["Lambda_LambdaBar_CHSH_peripheral"] > 2.5
    assert r11["Lambda_LambdaBar_CHSH_central"] < 1.6


def test_frontier108_nvg_eft_perturbative_unitarity_1loop_rg() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier108_nvg_eft_perturbative_unitarity_1loop_rg_audit.py",
        "nvg_frontier108_nvg_eft_perturbative_unitarity_1loop_rg_audit_results.json",
        "FRONTIER108_EFT_UNITARITY_1LOOP_RG",
    )
    assert d["negative_controls"]["zero_coupling_a0"] == 0.0
    vis = d["visible_stueckelberg_EFT"]
    assert vis["Lambda_unitarity_GeV"] > 5.0
    assert vis["rg_1loop"]["Lambda_LP_GeV"] > 200.0
    d150 = next(r for r in d["dark_vector_EFT"] if r["m_WD_MeV"] == 150.0)
    d350 = next(r for r in d["dark_vector_EFT"] if r["m_WD_MeV"] == 350.0)
    assert d150["perturbative_gD_lt_4pi"] is True
    assert d350["perturbative_gD_lt_4pi"] is False


def test_frontier109_desi_dr2_w0wa_cov_and_bbn_neff() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier109_desi_dr2_w0wa_cov_and_bbn_neff_boltzmann_audit.py",
        "nvg_frontier109_desi_dr2_w0wa_cov_and_bbn_neff_boltzmann_audit_results.json",
        "FRONTIER109_DESI_DR2_W0WA_AND_BBN_NEFF",
    )
    pa = d["part_a_desi_dr2_13x13"]
    assert pa["n_desi_points"] == 13
    assert pa["neg_control_cpl_w_minus1_wa_0_E_max_diff"] < 1.0e-12
    mods = pa["models"]
    assert mods["DESI_only_Free_CPL_w0wa"]["chi2_DESI_13"] < mods["DESI_only_Flat_LCDM"]["chi2_DESI_13"]
    assert mods["NVG_F19_Cuscuton_w0wa_profiled"]["chi2_DESI_13"] < mods["NVG_F80_EarlyEDE_w_minus1"]["chi2_DESI_13"]
    pb = d["part_b_bbn_neff_boltzmann"]
    assert pb["negative_control_zero_eps"]["Delta_Neff_BBN"] == 0.0
    r350 = next(r for r in pb["scan_mWD_350MeV"] if r["epsilon"] == 1.0e-8)
    assert r350["tau_WD_s"] < 1.0e-5 and r350["Delta_Neff_BBN"] < 1.0e-6


def test_frontier110_th229_nuclear_clock_nedm_vs_12p82ghz_axion() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier110_th229_nuclear_clock_nedm_12p82ghz_axion_audit.py",
        "nvg_frontier110_th229_nuclear_clock_nedm_12p82ghz_axion_audit_results.json",
        "FRONTIER110_TH229_NUCLEAR_CLOCK_NEDM_AXION",
    )
    assert d["negative_controls"]["zero_DM"]["theta0_osc"] == 0.0
    jila = d["jila_229Th_nuclear_clock"]
    assert jila["nvg_53ueV_100pct_DM"]["th229_frac_shift"] < 1.0e-33
    assert 1.0e-13 < jila["ultralight_crossover_mass_eV_at_fixed_fa"] < 1.0e-11
    nedm = d["psi_n2EDM"]
    assert nedm["static_PQ_theta_bar_limit"] < 5.0e-12
    assert nedm["osc_shortfall_factor"] > 1.0e6
    assert d["f99_madmax_20disk_50um_reference"]["days_1sigma_SPD20mK"] < 0.05


def test_frontier111_quantum_collapse_full_decoherence_budget_map() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier111_quantum_collapse_full_decoherence_budget_map_audit.py",
        "nvg_frontier111_quantum_collapse_full_decoherence_budget_map_audit_results.json",
        "FRONTIER111_QUANTUM_COLLAPSE_DECOHERENCE_MAP",
    )
    assert d["negative_controls"]["Gamma_DP_zero_G_Hz"] == 0.0
    assert d["negative_controls"]["Gamma_env_all_sources_off_Hz"] == 0.0
    by_name = {r["name"]: r for r in d["platforms"]}
    assert by_name["Vienna_Optical_SiO2_200nm_Trap"]["dominant_bottleneck_channel"] == "optical_recoil_Hz"
    assert by_name["Vienna_Optical_SiO2_200nm_Trap"]["P_max_mbar_for_SNR3"] == 0.0
    assert by_name["Ground_Laserless_Diamond_1um_FreeFall_NbShield"]["SNR_DP"] > 5.0
    assert by_name["Ground_Meissner_Nb_1um_FreeFall_NbShield"]["SNR_DP"] > 25.0
    assert by_name["Space_MAQRO_Diamond_500nm_1e16mbar"]["SNR_DP"] > 5.0
    assert by_name["Space_MAQRO_Diamond_1um_1e16mbar"]["SNR_DP"] > 500.0
