#!/usr/bin/env python3
"""Regression tests for NVG Cycle 24 (Frontiers 124-128 & Publication Figures)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent / "docs" / "unified" / "figures"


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


def test_frontier124_3d_pseudospectral_navier_stokes() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit.py",
        "nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit_results.json",
        "FRONTIER124_MATH_3D_PSEUDOSPECTRAL_NAVIER_STOKES",
    )
    nc = d["negative_controls"]
    assert nc["zero_field_E_final"] == 0.0
    assert nc["shear_wave_rel_err"] < 1.0e-5
    assert nc["max_div_classical"] < 1.0e-12 and nc["max_div_nvg"] < 1.0e-12
    sm = d["summary_metrics"]
    assert sm["peak_Omega_classical"] > 2.0 * sm["Omega_0"]
    assert sm["enstrophy_reduction_frac"] > 0.40
    assert sm["BKM_reduction_frac"] > 0.15


def test_frontier125_2d_magnetic_quantum_chaos_gue() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit.py",
        "nvg_frontier125_math_2d_magnetic_quantum_chaos_gue_riemann_audit_results.json",
        "FRONTIER125_MATH_2D_MAGNETIC_QUANTUM_CHAOS_GUE_RIEMANN",
    )
    assert d["hermiticity_max_err"] < 1.0e-13
    h = d["spectral_hierarchy"]
    assert 0.34 < h["2D_Rectangle_Poisson_control"] < 0.44
    assert 0.49 < h["2D_Hayward_Cavity_GOE_alpha0"] < 0.56
    assert 0.57 < h["2D_Magnetic_Hayward_GUE_alpha0p137"] < 0.64
    assert abs(h["2D_Magnetic_Hayward_GUE_alpha0p137"] - h["Riemann_100_zeros_F120"]) < 0.035


def test_frontier126_2d_born_rule_double_slit_vortex() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier126_math_2d_born_rule_double_slit_vortex_relaxation_audit.py",
        "nvg_frontier126_math_2d_born_rule_double_slit_vortex_relaxation_audit_results.json",
        "FRONTIER126_MATH_2D_BORN_RULE_DOUBLE_SLIT_VORTEX",
    )
    nc = d["negative_control_D0"]
    assert abs(nc["F_final"] - nc["F0"]) < 1.0e-13
    fl = d["flow_D1"]
    assert fl["mass_err_max"] < 1.0e-12
    assert fl["monotone_kl"] is True and fl["monotone_l1"] is True
    assert fl["F_final"] < 0.02 * fl["F0"]
    assert fl["corr_final"] > 0.985


def test_frontier127_rxte_microquasar_real_data() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier127_rxte_microquasar_32_hfqpo_real_data_kerr_vs_nvg_audit.py",
        "nvg_frontier127_rxte_microquasar_32_hfqpo_real_data_kerr_vs_nvg_audit_results.json",
        "FRONTIER127_RXTE_MICROQUASAR_32_HFQPO_REAL_DATA",
    )
    assert d["negative_controls"]["Schwarzschild_r10p8_phi_rel_err"] < 1.0e-5
    assert len(d["rxte_microquasars"]) == 3
    for r in d["rxte_microquasars"]:
        assert r["ModelA_theta_r"]["inferred_spin_Kerr"]["status"] == "bracketed"
        assert r["ModelA_theta_r"]["inferred_spin_NVG"]["status"] == "bracketed"
        assert r["ModelA_theta_r"]["delta_nu_NVG_Hz"] > 0.0


def test_frontier128_gw_echo_matched_filter_and_passport() -> None:
    d = _load_and_check_spec_v2(
        "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit.py",
        "nvg_frontier128_gw_echo_matched_filter_ligo_et_and_2026_2035_passport_audit_results.json",
        "FRONTIER128_GW_ECHO_MATCHED_FILTER_AND_PASSPORT",
    )
    by_det = {r["detector"]: r for r in d["detector_matched_filter"]}
    assert by_det["aLIGO_O4"]["Kerr_SNR_40Mpc"] == 0.0
    assert by_det["Einstein_Telescope_ETD"]["GW150914_62Msun_echo_SNR_40Mpc"] == 0.0
    assert by_det["aLIGO_O4"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] < by_det["LIGO_Asharp_O5"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] < by_det["Einstein_Telescope_ETD"]["NVG_4p8Msun_R0p50_SNR_40Mpc"]
    assert by_det["Einstein_Telescope_ETD"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] > 8.0
    # T5 fix: Flanagan-Hughes prefactor 2G/(5 pi^2 c^3 D^2) (was 4G/(5 pi c^3 D^2), SNR x sqrt(2 pi) too high).
    assert abs(by_det["Einstein_Telescope_ETD"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] - 9.6018) < 1.0e-3
    assert abs(by_det["Einstein_Telescope_ETD"]["NVG_4p8Msun_R0p50_horizon_SNR8_Mpc"] - 48.009) < 1.0e-2
    assert abs(by_det["aLIGO_O4"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] - 0.3917) < 1.0e-3
    assert abs(by_det["LIGO_Asharp_O5"]["NVG_4p8Msun_R0p50_SNR_40Mpc"] - 0.9449) < 1.0e-3
    assert len(d["passport_2026_2035"]) == 8


def test_cycle24_publication_figures_exist() -> None:
    expected = [
        "cycle24_f124_3d_navier_stokes_vorticity.png",
        "cycle24_f125_2d_quantum_chaos_gue_vs_riemann.png",
        "cycle24_f126_2d_born_rule_double_slit.png",
        "cycle24_f127_rxte_microquasars_kerr_vs_nvg.png",
        "cycle24_f128_gw_echo_et_and_passport_2026_2035.png",
    ]
    for fn in expected:
        p = FIG_DIR / fn
        assert p.is_file() and p.stat().st_size > 20_000, f"Missing or too small figure: {p}"
