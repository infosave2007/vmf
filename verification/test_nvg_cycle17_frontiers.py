#!/usr/bin/env python3
"""Regression tests for NVG Cycle 17 (Frontiers 86-90: Direct Experimental & Observational Proofs)."""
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


def test_frontier86_hades_fireball_dileptons() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier86_hades_dilepton_fireball_direct_test_audit.py",
        "nvg_frontier86_hades_dilepton_fireball_direct_test_audit_results.json",
        "FRONTIER86_HADES_FIREBALL_DILEPTON_DIRECT_AUDIT",
    )
    h = d["hades_auau_2p42GeV_4volume"]
    assert abs(h["NVG_ArchA"]["z_score_vs_HADES_71p8"]) < 3.0
    assert h["BrownRho_control"]["IMR_excess_vs_NVG"] > 2.5
    assert d["negative_controls"]["cold_T5MeV_IMR_yield"] < 1.0e-12


def test_frontier87_z120_lbnl_jinr_blind_chains() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier87_z120_berkeley_dubna_blind_chains_audit.py",
        "nvg_frontier87_z120_berkeley_dubna_blind_chains_audit_results.json",
        "FRONTIER87_Z120_LBNL_JINR_BLIND_CHAINS",
    )
    assert d["LBNL_50Ti_249Cf"]["optimal_channel"] == "4n"
    assert 50.0 < d["LBNL_50Ti_249Cf"]["channels_2n_3n_4n"]["4n"]["peak_sigma_fb"] < 300.0
    assert d["JINR_54Cr_248Cm"]["optimal_channel"] == "4n"
    assert d["pre_registered_decay_chains_295_to_300"]["JINR_4n_298_120_feeds_294Og"][0]["daughter"] == "294(118)"
    assert d["negative_controls"]["LBNL_50Ti_249Cf_LDM_suppression_decades"] > 3.5


def test_frontier88_ship_darkquest_faser2_darkside20k() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier88_ship_darkquest_darkside20k_direct_yields_audit.py",
        "nvg_frontier88_ship_darkquest_darkside20k_direct_yields_audit_results.json",
        "FRONTIER88_SHIP_DARKQUEST_FASER2_DARKSIDE20K_YIELDS",
    )
    ds = d["darkside20k_recoil_vs_migdal"]
    assert ds["pure_elastic_recoil_detectable"] is False
    assert ds["E_R_max_elastic_keV_nr"] < ds["DS20k_elastic_S2_threshold_keV_nr"]
    assert ds["migdal_channel_benchmarks"]["dark_QCD_350MeV_100pct"]["epsilon_reach_DarkSide20k_Migdal"] < 1.0e-8
    assert d["benchmark_highlights"]["SHiP_350MeV_eps1e7"]["signal_events"] > 100.0
    assert all(v == 0.0 for v in d["negative_controls"]["zero_epsilon_yields"].values())


def test_frontier89_haloscope_band_3d_scan_budget() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit.py",
        "nvg_frontier89_haloscope_uncertainty_band_3d_scan_budget_audit_results.json",
        "FRONTIER89_HALOSCOPE_BAND_3D_SCAN_BUDGET",
    )
    b1 = d["part_a_frequency_band"]["parametric_band"]["band_1sigma_GHz"]
    assert 11.5 < b1[0] < 12.8153 < b1[1] < 14.0
    assert d["part_b_3d_cavity_and_anomalous_cu"]["copper_20mK_anomalous_Q0"] < 60000.0
    wd = {r["receiver"]: r for r in d["part_c_dicke_scan_budget"]["benchmarks"]["10L_PhasedArray_WhiteDwarf_2p8e13"]}
    dfsz = {r["receiver"]: r for r in d["part_c_dicke_scan_budget"]["benchmarks"]["10L_PhasedArray_DFSZ_100pctDM"]}
    assert wd["SPD_20mK_Rdc1e4Hz"]["feasible_within_1yr_1sigma"] is True
    assert dfsz["SPD_20mK_Rdc1e4Hz"]["feasible_within_1yr_1sigma"] is False


def test_frontier90_gw_echo_matched_filter_o4_o5_et_ce() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier90_gw_echo_matched_filter_o5_et_ce_audit.py",
        "nvg_frontier90_gw_echo_matched_filter_o5_et_ce_audit_results.json",
        "FRONTIER90_GW_ECHO_MATCHED_FILTER_O4_O5_ET_CE",
    )
    gw23 = d["horizonful_honest_benchmarks"]["GW230529_nominal_4p80Msun_a0p65_201Mpc"]
    assert gw23["is_horizonless"] is False
    assert gw23["detectors"]["CE_40km"]["rho_echo_comb_only"] == 0.0
    mg40 = d["horizonless_echo_benchmarks"]["MassGap_4p80Msun_spinLifted_a0p88_40Mpc"]["R_0.85"]
    assert mg40["detectors"]["ET_D"]["rho_echo_comb_only"] >= 5.0
    assert mg40["detectors"]["CE_40km"]["rho_echo_comb_only"] >= 5.0
    assert all(v["rho_echo_comb_only"] == 0.0 for v in d["negative_control_R0"]["detectors"].values())


def test_frontier91_hades_hepdata_acceptance_chi2() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier91_hades_hepdata_acceptance_chi2_audit.py",
        "nvg_frontier91_hades_hepdata_acceptance_chi2_audit_results.json",
        "FRONTIER91_HADES_HEPDATA_ACCEPTANCE_CHI2",
    )
    f3 = d["part_a_hepdata_fig3_confrontation"]
    assert f3["primary_20_bins_225_950MeV_total_err"]["NVG_ArchA"]["chi2_per_dof"] < 1.0
    assert f3["Delta_chi2_BrownRho_minus_NVG_20bins"] > 10.0
    assert f3["Delta_chi2_VacuumVMD_minus_NVG_20bins"] > 75.0
    f2 = d["part_b_3d_mc_acceptance_and_fig2"]
    assert f2["impossible_cut_181deg_control"] == 0.0
    assert f2["fig2_in_acceptance_chi2"]["NVG_ArchA"]["chi2_per_dof"] < 1.0

