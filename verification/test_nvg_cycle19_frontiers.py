#!/usr/bin/env python3
"""Regression tests for NVG Cycle 19 (Frontiers 97-101)."""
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


def test_frontier97_she_beta4_n172_subshell_diagnosis() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier97_she_beta4_n172_subshell_diagnosis_audit.py",
        "nvg_frontier97_she_beta4_n172_subshell_diagnosis_audit_results.json",
        "FRONTIER97_SHE_BETA4_N172_DIAGNOSIS",
    )
    assert d["frontier93_baseline_RMS_MeV"] > 1.60
    bm = d["best_model_details"]
    assert bm["RMS_all18_MeV"] < 1.15
    assert bm["RMS_heldout_N_ge_175_MeV"] < 1.10
    assert bm["scatter_around_bias_RMS_MeV"] < 0.65
    og_step = d["refined_Z119_Z120_chains"]["JINR_298_120"][1]
    assert og_step["parent"] == "294(118)"
    assert 10.5 < og_step["Q_alpha_MeV"] < 11.5


def test_frontier98_star_full_qgp_omega_dileptons() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier98_star_full_qgp_omega_dileptons_audit.py",
        "nvg_frontier98_star_full_qgp_omega_dileptons_audit_results.json",
        "FRONTIER98_STAR_FULL_QGP_OMEGA_DILEPTONS",
    )
    s19 = d["STAR_AuAu_19p6GeV_full_0p16_2p83GeV"]["models"]
    s200 = d["STAR_AuAu_200GeV_full_0p20_2p85GeV"]["models"]
    assert s19["NVG_ArchA_plus_omega_QGP"]["chi2"] < 3.0
    assert s200["NVG_ArchA_plus_omega_QGP"]["chi2"] < s200["Vacuum_VMD_plus_omega_QGP"]["chi2"]


def test_frontier99_madmax_20disk_tmatrix_tolerance() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier99_madmax_20disk_tmatrix_tolerance_audit.py",
        "nvg_frontier99_madmax_20disk_tmatrix_tolerance_audit_results.json",
        "FRONTIER99_MADMAX_20DISK_TMATRIX_TOLERANCE",
    )
    assert d["negative_controls"]["empty_mirror_beta2"] == 1.0
    assert d["negative_controls"]["eps_1_20disks_beta2"] == 1.0
    assert d["design"]["broadband_50MHz_mean_beta2"] > 1500.0
    assert d["max_gap_jitter_um_90pct_retention"] >= 100.0
    b50 = d["DFSZ_scan_budget_vs_jitter"]["sigma_50um"]
    assert b50["days_1sigma_SqJPA"] < 365.0
    assert b50["days_1sigma_SPD20mK"] < 0.05


def test_frontier100_migdal_spectrum_8b_neutrino_floor() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier100_migdal_spectrum_neutrino_floor_ar_xe_si_audit.py",
        "nvg_frontier100_migdal_spectrum_neutrino_floor_ar_xe_si_audit_results.json",
        "FRONTIER100_MIGDAL_SPECTRUM_8B_NEUTRINO_FLOOR",
    )
    assert d["negative_controls"]["zero_eps_DM_Migdal"] == 0.0
    assert d["negative_controls"]["zero_8B_CEvNS"] == 0.0
    assert d["lowest_epsilon_target_350MeV"] == "SuperCDMS_HV_Si28"
    targets = d["benchmarks"]["dark_QCD_350MeV_100pct"]
    assert targets["DarkSide20k_Ar40"]["elastic_detectable"] is False
    assert targets["XENONnT_LZ_Xe131"]["elastic_detectable"] is False
    assert targets["SuperCDMS_HV_Si28"]["elastic_detectable"] is True
    assert targets["SuperCDMS_HV_Si28"]["best_epsilon_reach"] < 2.0e-9
    ne_counts = targets["DarkSide20k_Ar40"]["DM_at_eps1e8"]["N_Migdal_by_Ne"]
    assert float(ne_counts["2"]) > float(ne_counts["3"]) > float(ne_counts["6"])


def test_frontier101_gw_incoherent_trials_stacking_clock() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier101_gw_incoherent_trials_stacking_clock_audit.py",
        "nvg_frontier101_gw_incoherent_trials_stacking_clock_audit_results.json",
        "FRONTIER101_GW_INCOHERENT_TRIALS_STACKING_CLOCK",
    )
    assert d["negative_controls"]["R0_echo_rho"] == 0.0
    assert d["negative_controls"]["R0_incoherent_Z"] == 0.0
    assert d["negative_controls"]["CE_F96_vs_Nt1_coh_diff"] < 1.0e-12
    ce = d["detector_audits"]["CE_40km"]
    et = d["detector_audits"]["ET_D"]
    ce_1000 = ce["years_to_5sig_global_R0p85"]["Ntrials_1000"]
    assert ce_1000["incoherent_K1_optDcut_yrs"] < ce_1000["incoherent_K1_fullDtrig_yrs"]
    assert ce_1000["incoherent_K1_optDcut_yrs"] < 3.5
    assert et["years_to_5sig_global_R0p85"]["Ntrials_1000"]["incoherent_K1_optDcut_yrs"] > 10.0
