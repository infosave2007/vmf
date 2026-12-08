#!/usr/bin/env python3
"""Regression tests for NVG Cycle 18 (Frontiers 92-96)."""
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


def test_frontier92_multi_experiment_hades_star_dalitz() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier92_multi_experiment_hades_star_dalitz_audit.py",
        "nvg_frontier92_multi_experiment_hades_star_dalitz_audit_results.json",
        "FRONTIER92_HADES_DALITZ_AND_STAR_BES_HEPDATA",
    )
    h23 = d["part_a_hades_23bin_with_dalitz"]["total_stat_syst_23bins"]
    assert h23["NVG_ArchA"]["chi2_per_dof"] < 0.50
    assert h23["BrownRho_control"]["chi2"] > h23["NVG_ArchA"]["chi2"] + 15.0
    st200 = d["part_b_star_bes_ins1340691"]["STAR_AuAu_200GeV_Table5"]["results"]
    assert st200["NVG_ArchA"]["chi2_per_dof"] < 1.3
    assert st200["NVG_ArchA"]["chi2"] < st200["Vacuum_VMD"]["chi2"]


def test_frontier93_z119_riken_and_she_calibration() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier93_z119_riken_and_she_z112_118_calibration_audit.py",
        "nvg_frontier93_z119_riken_and_she_z112_118_calibration_audit_results.json",
        "FRONTIER93_Z119_RIKEN_AND_SHE_CALIBRATION",
    )
    rik = d["RIKEN_51V_248Cm_Z119"]
    assert rik["optimal_channel"] == "4n"
    assert 1.0 < rik["channels_2n_3n_4n"]["4n"]["peak_sigma_fb"] < 50.0
    assert d["pre_registered_decay_chains_295_to_297_119"]["RIKEN_4n_295_119"][1]["daughter"] == "287(115)"
    assert d["she_18_nucleus_Qalpha_calibration"]["N_transitions"] == 18
    assert d["negative_control_LDM_suppression_decades"] > 3.0


def test_frontier94_wd_global_exclusion_survival_map() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier94_wd_global_exclusion_survival_map_audit.py",
        "nvg_frontier94_wd_global_exclusion_survival_map_audit_results.json",
        "FRONTIER94_WD_GLOBAL_EXCLUSION_SURVIVAL_MAP",
    )
    bm = d["benchmark_audit_F88"]
    assert bm["150MeV_eps1e6_pure_portal"]["excluded_pure_portal"] is True
    assert bm["150MeV_eps1e7_pure_portal"]["excluded_pure_portal"] is False
    assert bm["350MeV_eps1e7_pure_portal"]["excluded_pure_portal"] is False
    assert bm["350MeV_eps1e8_joint_chi"]["excluded_with_chi_DS50_100pct"] is False
    assert bm["350MeV_eps1e8_joint_chi"]["probed_by_DS20k_Migdal_100pct"] is True
    assert d["negative_controls"]["eps_zero"]["SHiP_events"] == 0.0


def test_frontier95_dfsz_photon_haloscope_madmax_organ() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier95_dfsz_photon_haloscope_madmax_organ_audit.py",
        "nvg_frontier95_dfsz_photon_haloscope_madmax_organ_audit_results.json",
        "FRONTIER95_DFSZ_PHOTON_HALOSCOPE_MADMAX_ORGAN",
    )
    mad_dfsz = {r["receiver"]: r for r in d["scan_budgets"]["MADMAX_10T_DFSZ_100pctDM"]}
    org_dfsz = {r["receiver"]: r for r in d["scan_budgets"]["ORGAN_14T_16cav_DFSZ_100pctDM"]}
    assert mad_dfsz["Squeezed_4p5dB_JPA"]["days_1sigma_band"] < 1.0
    assert org_dfsz["SPD_20mK_Rdc1e4Hz"]["days_1sigma_band"] < 5.0
    assert d["speedup_MADMAX_SqJPA_over_F89_Ferrite_SPD"] > 1.0e6
    assert d["negative_controls"]["zero_B_P_W"] == 0.0


def test_frontier96_gw_stacking_discovery_clock() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier96_gw_stacking_discovery_clock_o5_et_ce_audit.py",
        "nvg_frontier96_gw_stacking_discovery_clock_o5_et_ce_audit_results.json",
        "FRONTIER96_GW_STACKING_DISCOVERY_CLOCK",
    )
    ce_echo = d["echo_stacking_clocks"]["CE_40km"]["scenarios"]["RMG55_fspin0.20"]
    et_echo = d["echo_stacking_clocks"]["ET_D"]["scenarios"]["RMG55_fspin0.20"]
    o5_echo = d["echo_stacking_clocks"]["LIGO_Asharp_O5"]["scenarios"]["RMG55_fspin0.20"]
    assert ce_echo["R0p85_years_to_5sigma"] < et_echo["R0p85_years_to_5sigma"] < o5_echo["R0p85_years_to_5sigma"]
    assert ce_echo["R0p85_years_to_5sigma"] < 1.0
    assert d["negative_controls"]["zero_rate_snr2_yr"] == 0.0
    assert abs(d["negative_controls"]["GR_lt1e4_df_rel"]) < 1.0e-7
