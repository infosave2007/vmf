#!/usr/bin/env python3
"""Regression tests for NVG Cycle 25 (Frontiers 129-134: Prize & Grant Foundational Derivations)."""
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


def test_frontier129_gup_bbm_fisher_qsl() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier129_gup_entropic_uncertainty_quantum_speed_limit_audit.py",
        "nvg_frontier129_gup_entropic_uncertainty_quantum_speed_limit_audit_results.json",
        "FRONTIER129_GUP_ENTROPIC_UNCERTAINTY_QSL",
    )
    gc = d["wavepacket_audits"]["gaussian_control"]
    assert abs(gc["Heisenberg_dx_dp"] - 0.5) < 1.0e-4
    assert abs(gc["BBM_sum_Sx_Sp"] - d["BBM_theoretical_lower_bound_1_plus_ln_pi"]) < 1.0e-4
    assert abs(d["gup_minimum_length_fm"]["beta0_control_fm"]) == 0.0
    assert 0.22 < d["gup_minimum_length_fm"]["hadronic_W0_859MeV_fm"] < 0.24


def test_frontier130_lindblad_einselection_qubit_t2() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier130_lindblad_pointer_einselection_qubit_t2_floor_audit.py",
        "nvg_frontier130_lindblad_pointer_einselection_qubit_t2_floor_audit_results.json",
        "FRONTIER130_LINDBLAD_EINSELECTION_T2_FLOOR",
    )
    assert abs(d["negative_control_unitary"]["purity_final"] - 1.0) < 1.0e-9
    ein = d["lindblad_einselection_70_30"]
    assert ein["max_born_weight_drift"] < 1.0e-13
    assert ein["coherence_rel_err"] < 1.0e-6
    by_p = {r["platform"]: r for r in d["quantum_hardware_t2_bounds"]}
    assert not by_p["Superconducting_Transmon_Qubit"]["DP_dominant_over_lab"]
    assert by_p["Cryo_Meissner_Nb_1um_Sphere_F111"]["DP_dominant_over_lab"]


def test_frontier131_rhic_lhc_open_quantum_bell_concurrence() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier131_rhic_lhc_open_quantum_bell_concurrence_audit.py",
        "nvg_frontier131_rhic_lhc_open_quantum_bell_concurrence_audit_results.json",
        "FRONTIER131_RHIC_LHC_OPEN_QUANTUM_BELL_CONCURRENCE",
    )
    assert abs(d["negative_control_vacuum"]["S_CHSH"] - 2.0 * math.sqrt(2.0)) < 1.0e-12
    e7 = next(r for r in d["beam_energy_scan"] if r["sqrt_s_NN_GeV"] == 7.7)
    e200 = next(r for r in d["beam_energy_scan"] if r["sqrt_s_NN_GeV"] == 200.0)
    assert e7["violates_Bell_gt2"] and e7["concurrence"] > 0.70
    assert (not e200["violates_Bell_gt2"]) and e200["concurrence"] == 0.0


def test_frontier132_real_gwtc_full_catalog_echo_census() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit.py",
        "nvg_frontier132_real_gwtc_full_catalog_horizonless_echo_census_audit_results.json",
        "FRONTIER132_REAL_GWTC_FULL_CATALOG_ECHO_CENSUS",
    )
    cs = d["catalog_summary"]
    assert cs["total_unique_events"] >= 280
    assert cs["heavy_bbh_classical_horizon_fraction"] == 1.0
    assert cs["horizonless_a0p88_count"] >= 3
    assert d["gw150914_benchmark"]["has_horizon_a0p68"] is True
    # T5 fix (F128 prefactor): ET-D echo SNR at the event distance, Flanagan-Hughes 2G/(5 pi^2 c^3 D^2).
    ev = {r["name"]: r for r in d["low_mass_and_mass_gap_events"]}
    assert abs(ev["GW170817"]["ET_D_echo_SNR_at_event_DL"] - 5.7277) < 1.0e-3
    assert ev["GW170817"]["ET_D_echo_SNR_at_event_DL"] < 8.0
    assert abs(ev["GW190425"]["ET_D_echo_SNR_at_event_DL"] - 1.7152) < 1.0e-3
    assert abs(ev["GW230529_181500"]["ET_D_echo_horizon_SNR8_Mpc"] - 48.376) < 1.0e-2


def test_frontier133_hayward_hawking_page_curve() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier133_hayward_hawking_temperature_page_curve_remnant_audit.py",
        "nvg_frontier133_hayward_hawking_temperature_page_curve_remnant_audit_results.json",
        "FRONTIER133_HAYWARD_HAWKING_PAGE_CURVE",
    )
    assert d["negative_control_schwarzschild_max_err"] < 1.0e-12
    er = d["extremal_remnant"]
    assert abs(er["M_remnant_NVG_Msun"] - 1.9369) < 0.0005
    assert er["T_H_at_M_crit"] == 0.0
    ep = d["evaporation_and_page_curve"]
    assert ep["S_Page_peak"] > ep["S_Page_final"] * 1.5


def test_frontier134_spectral_form_factor_scrambling() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier134_spectral_form_factor_ramp_black_hole_scrambling_audit.py",
        "nvg_frontier134_spectral_form_factor_ramp_black_hole_scrambling_audit_results.json",
        "FRONTIER134_SPECTRAL_FORM_FACTOR_BLACK_HOLE_SCRAMBLING",
    )
    sm = d["sff_summary"]
    assert sm["Poisson_2D"]["ramp_slope"] < 0.25
    assert sm["Magnetic_Hayward_GUE_2D"]["ramp_slope"] > 0.50
    assert sm["Riemann_100_zeros"]["ramp_slope"] > 0.45
