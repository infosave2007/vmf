"""Pytest suite for Bridge 10: Trace Anomaly, Conformality Without Deconfinement, Stueckelberg Lock & YM Dilaton."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6
import nvg_unified_trace_anomaly_dilaton_bridge as b10

ARTIFACT_PATH = HERE / "nvg_unified_trace_anomaly_dilaton_results.json"
SCRIPT_PATH = HERE / "nvg_unified_trace_anomaly_dilaton_bridge.py"


@pytest.fixture(scope="module")
def artifact() -> dict:
    assert ARTIFACT_PATH.exists(), f"Missing generated artifact: {ARTIFACT_PATH}"
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def test_zero_evidence_schema_and_live_validate(tmp_path: Path, artifact: dict) -> None:
    assert artifact["schema_version"] == b10.SCHEMA_VERSION
    assert artifact["bridge_id"] == b10.BRIDGE_ID
    assert artifact["status"] == b10.STATUS_PASS
    assert artifact["evidence_weight"] == 0.0
    assert artifact["observed_likelihood"] is None
    assert all(bool(v) for v in artifact["gates"].values())

    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), "--validate", str(ARTIFACT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    bad_w = tmp_path / "bad_weight.json"
    mod_w = json.loads(json.dumps(artifact))
    mod_w["evidence_weight"] = 1.0
    bad_w.write_text(json.dumps(mod_w), encoding="utf-8")
    ok, errs = b10.validate_artifact(bad_w)
    assert not ok and any("evidence_weight" in e for e in errs)

    bad_sha = tmp_path / "bad_sha.json"
    mod_sha = json.loads(json.dumps(artifact))
    mod_sha["provenance"]["bridge9a_results_sha256"] = "0" * 64
    bad_sha.write_text(json.dumps(mod_sha), encoding="utf-8")
    ok, errs = b10.validate_artifact(bad_sha)
    assert not ok and errs


def test_trace_anomaly_identity_and_all_8_survivors(artifact: dict) -> None:
    tac = artifact["trace_anomaly_and_conformality"]
    assert tac["max_trace_identity_rel"] < 1.0e-10
    assert tac["max_cs2_decomposition_abs_err"] < 1.0e-10
    assert tac["max_quartic_vector_trace_abs_MeV_fm3"] < 1.0e-14

    h2h = tac["head_to_head_6_models"]
    assert len(h2h) == 6
    assert h2h[0]["model"] == "NVG-Bridge8"
    assert h2h[0]["passes_all_6_criteria"] is True
    assert not any(r["passes_all_6_criteria"] for r in h2h[1:])

    survs = tac["all_8_survivors_conformality"]
    assert len(survs) == 8
    for s in survs:
        assert s["Delta_Mmax"] > 0.0
        assert s["d_c_Mmax"] < 0.20
        assert s["gamma_Mmax"] < 1.75
        assert s["non_monotonic_cs2_peak"] is True
        assert s["W_over_W0_at_Mmax"] > 1.0
        assert s["M_eff_over_M_N_at_Mmax"] < 0.20


def test_stueckelberg_lock_negative_control_and_migdal_shifman(artifact: dict) -> None:
    st_ctrl = artifact["stueckelberg_decoupling_and_negative_control"]
    assert 0.40 < st_ctrl["n_lock_fm3"] < 0.72
    rows = st_ctrl["stueckelberg_on_vs_off_control"]
    assert all(r["W_over_W0_stueckelberg_OFF_control"] < 1.0 for r in rows)
    assert rows[-1]["W_over_W0_stueckelberg_ON"] > 1.0

    ms_rows = artifact["migdal_shifman_ym_dilaton_audit"]["summary_rows"]
    assert len(ms_rows) == 5
    for r in ms_rows:
        assert r["M_max_Msun"] >= 2.08
        assert r["Delta_Mmax"] > 0.0
        assert r["d_c_Mmax"] < 0.20
        assert r["W_over_W0_at_Mmax"] > 1.0
        assert r["m_W_eff_over_vac_at_Mmax"] > 1.0


def test_finite_t_phase_diagram_and_hot_vs_cold_asymmetry(artifact: dict) -> None:
    ft = artifact["finite_t_phase_diagram_and_asymmetry"]
    assert ft["law2_control_T70_mu875_max_rel_diff"] < 1.0e-6
    assert 180.0 < ft["mu0_chiral_crossover_T_MeV"] < 215.0
    assert ft["mu0_trace_anomaly_peak_Delta"] > 0.22
    assert 14.0 < ft["liquid_gas_critical_point"]["T_c_MeV"] < 17.0

    contours = ft["contours"]
    assert len(contours["chiral_crossover_M_half"]) >= 10
    assert len(contours["stueckelberg_separatrix_W_eq_W0"]) >= 10
    assert len(contours["conformal_Delta_zero"]) >= 10

    th_mu0 = ft["thermal_axis_mu0"]
    assert th_mu0["NVG_quartic"][-1]["W_over_W0"] < 1.0
    assert th_mu0["MS_Evac_250"][-1]["W_over_W0"] < 0.97

    # Independent tiny live sanity check on W(6*n0) vs hot W(240, 0)
    b9a_raw = json.loads((HERE / "nvg_unified_ns_microphysics_results.json").read_text(encoding="utf-8"))
    fp = b9a_raw["winner_microphysics"]["frozen_params"]
    p_win = b6.calibrate_envelope_point(fp["n0_fm3"], fp["M_eff_over_M_N"], fp["L_MeV"], zeta_rmf=fp["zeta_RMF"])
    cold_6n0 = b10.compute_exact_trace_decomposition(p_win, 6.0 * p_win.n0_fm3)
    assert math.isclose(cold_6n0["theta_exact_MeV_fm3"], cold_6n0["theta_sum_MeV_fm3"], rel_tol=1.0e-10)
    assert cold_6n0["W_over_W0"] > 1.0
