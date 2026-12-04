"""Pytest suite for Bridge 11: RHIC BES Cumulants, Lattice HRG & BNS Post-Merger Thermal EOS."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_unified_hic_bns_thermal_bridge as b11

ARTIFACT_PATH = HERE / "nvg_unified_hic_bns_thermal_results.json"
SCRIPT_PATH = HERE / "nvg_unified_hic_bns_thermal_bridge.py"


@pytest.fixture(scope="module")
def artifact() -> dict:
    assert ARTIFACT_PATH.exists(), f"Missing generated artifact: {ARTIFACT_PATH}"
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def test_zero_evidence_schema_and_live_validate(tmp_path: Path, artifact: dict) -> None:
    assert artifact["schema_version"] == b11.SCHEMA_VERSION
    assert artifact["bridge_id"] == b11.BRIDGE_ID
    assert artifact["status"] == b11.STATUS_PASS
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
    ok, errs = b11.validate_artifact(bad_w)
    assert not ok and any("evidence_weight" in e for e in errs)

    bad_sha = tmp_path / "bad_sha.json"
    mod_sha = json.loads(json.dumps(artifact))
    mod_sha["provenance"]["bridge9a_results_sha256"] = "0" * 64
    bad_sha.write_text(json.dumps(mod_sha), encoding="utf-8")
    ok, errs = b11.validate_artifact(bad_sha)
    assert not ok and errs


def test_rhic_bes_cumulants_and_skellam_control(artifact: dict) -> None:
    bes = artifact["rhic_bes_cumulants"]
    assert bes["max_susceptibility_d2P_vs_dnB_rel_diff"] < 1.0e-4

    nvg_rows = bes["nvg_bridge8_freezeout"]
    assert len(nvg_rows) == 10
    assert nvg_rows[0]["kappa_sigma2"] > 0.85
    assert nvg_rows[-1]["kappa_sigma2"] < 0.20

    sk_rows = bes["skellam_ideal_control"]
    assert sk_rows[0]["kappa_sigma2"] > 0.99
    assert all(0.85 < r["kappa_sigma2"] < 1.005 for r in sk_rows)
    assert all(nr["kappa_sigma2"] < sr["kappa_sigma2"] for nr, sr in zip(nvg_rows, sk_rows))

    rmf_bes = bes["rmf_comparators_freezeout"]
    assert len(rmf_bes) == 5


def test_lattice_mu0_and_tricritical_boundary(artifact: dict) -> None:
    lat = artifact["lattice_qcd_mu0_and_resonance_boundary"]
    row_130 = next(r for r in lat["mu0_thermodynamics_rows"] if r["T_MeV"] == 130.0)
    row_140 = next(r for r in lat["mu0_thermodynamics_rows"] if r["T_MeV"] == 140.0)
    assert row_130["full_hrg_P_rel_diff"] < 0.10
    assert row_140["full_hrg_I_rel_diff"] < 0.10

    tri = lat["resonance_tricritical_scan"]
    assert tri[0]["smooth_crossover"] is True
    assert tri[-1]["first_order_tricritical"] is True


def test_bns_merger_gamma_th_cpl_and_hot_tov(artifact: dict) -> None:
    bns = artifact["bns_post_merger_thermal_eos"]
    assert bns["max_gamma_th_vs_cpl_rel_err_T10_1to5n0"] < 0.02

    row60_6 = next(r for r in bns["nvg_thermal_grid_by_T_MeV"]["60"] if r["n_over_n0"] == 6.0)
    assert row60_6["W_over_W0_SNM"] > 1.0
    assert row60_6["W_over_W0_PNM"] > 1.0
    assert 1.30 < row60_6["Gamma_th_SNM"] < 1.65

    hot_tov = bns["hot_merger_tov_stars"]
    assert len(hot_tov) == 3
    for s in hot_tov:
        assert s["monotone_and_causal"] is True
        assert s["M_max_Msun"] >= 2.08
        assert s["Delta_Mmax"] > 0.0
        assert s["W_over_W0_at_Mmax"] > 1.0
