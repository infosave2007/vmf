#!/usr/bin/env python3
"""Regression tests for NVG Cycle 23 (Frontiers 118-123: Rigorous Mathematical Theorems & Proofs)."""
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


def test_frontier118_math_navier_stokes_no_blowup() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier118_math_navier_stokes_limiting_stress_no_blowup_audit.py",
        "nvg_frontier118_math_navier_stokes_limiting_stress_no_blowup_audit_results.json",
        "FRONTIER118_MATH_NAVIER_STOKES_NO_BLOWUP",
    )
    assert d["symbolic_proof"]["strict_sign_reversal_proved"] is True
    assert d["symbolic_proof"]["nvg_p1_lim_dZdt_over_Z3"] == "-nu0/Lam**4"
    ni = d["numerical_integrations"]
    assert ni["neg_ctrl_subcrit_p0"]["blew_up"] is False
    assert ni["supercrit_classical_p0_blowup"]["blew_up"] is True
    assert ni["supercrit_nvg_p1_Z0_5"]["blew_up"] is False
    assert ni["extreme_nvg_p1_Z0_500"]["blew_up"] is False
    assert ni["extreme_nvg_p1_Z0_500"]["Z_final"] < d["analytical_absorbing_ball_Z"]


def test_frontier119_math_yang_mills_stueckelberg_mass_gap() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier119_math_yang_mills_stueckelberg_mass_gap_audit.py",
        "nvg_frontier119_math_yang_mills_stueckelberg_mass_gap_audit_results.json",
        "FRONTIER119_MATH_YANG_MILLS_STUECKELBERG_MASS_GAP",
    )
    be = d["symbolic_bakry_emery_proof"]
    assert be["off_diagonal_zero"] is True
    assert be["bakry_emery_strict_mass_gap_MeV"] > 780.0
    assert d["negative_controls_massless_U1"]["beta_100"]["a_m_gap"] < 0.01
    n128 = next(r for r in d["transfer_matrix_N_convergence"] if r["N"] == 128)
    assert n128["a_m_gap"] > 0.10


def test_frontier120_math_riemann_berry_keating_hayward() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier120_math_riemann_berry_keating_hayward_spectral_audit.py",
        "nvg_frontier120_math_riemann_berry_keating_hayward_spectral_audit_results.json",
        "FRONTIER120_MATH_RIEMANN_BERRY_KEATING_HAYWARD",
    )
    rz = d["riemann_zeta_100_zeros"]
    assert rz["max_counting_error_N_bar_minus_n"] < 1.5
    assert 0.55 < rz["mean_spacing_ratio_r_unfolded"] < 0.70
    op = d["self_adjoint_1D_operators"]
    assert op["hayward_ell1_mean_spacing_r"] > 0.90
    assert op["smooth_1D_BK_mean_spacing_r"] > 0.90


def test_frontier121_math_geodesic_completeness_kretschmann() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier121_math_geodesic_completeness_kretschmann_sympy_audit.py",
        "nvg_frontier121_math_geodesic_completeness_kretschmann_sympy_audit_results.json",
        "FRONTIER121_MATH_GEODESIC_COMPLETENESS_KRETSCHMANN",
    )
    sp_p = d["symbolic_proof"]
    assert sp_p["exact_universal_core_bound_24_over_ell4"] is True
    assert sp_p["exact_schwarzschild_48M2_over_r6"] is True
    assert sp_p["lim_r0_Weyl_C2"] == "0"
    assert d["geodesic_completeness_M1"]["crossed_zero_to_opposite_chart"] is True
    assert d["geodesic_completeness_M1"]["energy_conservation_err"] < 1.0e-9
    assert d["geodesic_completeness_M5"]["crossed_zero_to_opposite_chart"] is True


def test_frontier122_math_inverse_spectral_echo_reconstruction() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit.py",
        "nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit_results.json",
        "FRONTIER122_MATH_INVERSE_SPECTRAL_ECHO_RECONSTRUCTION",
    )
    nc = d["negative_controls"]
    assert nc["Kerr_ell0_comb_Hz"] == 0.0 and nc["subcrit_horizon_ell1p2_comb_Hz"] == 0.0
    inv = d["inverse_reconstructions"]
    assert inv["clean_0pct"]["rel_error_pct"] < 1.0e-3
    assert inv["noise_1pct"]["rel_error_pct"] < 3.0
    assert inv["noise_5pct"]["rel_error_pct"] < 3.0


def test_frontier123_math_wasserstein_born_rule_h_theorem() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier123_math_wasserstein_born_rule_h_theorem_audit.py",
        "nvg_frontier123_math_wasserstein_born_rule_h_theorem_audit_results.json",
        "FRONTIER123_MATH_WASSERSTEIN_BORN_RULE_H_THEOREM",
    )
    nc = d["negative_control_D0"]
    assert abs(nc["F_final"] - nc["F0"]) < 1.0e-12
    assert abs(nc["W2_sq_final"] - nc["W2_sq_0"]) < 1.0e-12
    for key in ("wasserstein_flow_D1", "wasserstein_flow_D2"):
        wf = d[key]
        assert wf["monotone_H_theorem"] is True
        assert wf["log_sobolev_bound_satisfied"] is True
        assert wf["talagrand_W2_bound_satisfied"] is True
        assert wf["F_final"] <= wf["LSI_bound_final"]
