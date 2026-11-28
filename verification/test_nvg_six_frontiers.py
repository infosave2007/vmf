#!/usr/bin/env python3
"""Pytest verification suite for Cycle 7 (Frontiers 1-6 + nvg_bench package).

Verifies mathematical/physical gates, canonical JSON structure, source SHA-256
provenance, analytic controls, negative controls, and live nvg_bench API checks
with strict SPEC-v2 zero empirical evidence weight (evidence_weight = 0.0).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nvg_bench  # noqa: E402
import nvg_frontier1_bounce_nogo_litebird as f1  # noqa: E402
import nvg_frontier2_superheavy_island as f2  # noqa: E402
import nvg_frontier3_hyperons_fullgr_fmodes as f3  # noqa: E402
import nvg_frontier4_hayward_qnm_shadow_lisa as f4  # noqa: E402
import nvg_frontier5_hades_spectral_dileptons as f5  # noqa: E402
import nvg_frontier6_bench_scorecard as f6  # noqa: E402


FRONTIER_SPECS = (
    (f1, HERE / "nvg_frontier1_bounce_nogo_litebird_results.json"),
    (f2, HERE / "nvg_frontier2_superheavy_island_results.json"),
    (f3, HERE / "nvg_frontier3_hyperons_fullgr_fmodes_results.json"),
    (f4, HERE / "nvg_frontier4_hayward_qnm_shadow_lisa_results.json"),
    (f5, HERE / "nvg_frontier5_hades_spectral_dileptons_results.json"),
    (f6, HERE / "nvg_frontier6_bench_scorecard_results.json"),
)


def _load_and_check_canonical(mod: object, path: Path) -> dict:
    assert path.exists(), f"Missing artifact: {path}"
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    src_sha = hashlib.sha256(Path(mod.__file__).resolve().read_bytes()).hexdigest()
    assert data["source_sha256"] == src_sha
    assert data["gates"]["all_gates_passed"] is True
    canon = json.dumps(data, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    assert raw == canon
    return data


def test_frontier1_bounce_nogo_and_litebird() -> None:
    data = _load_and_check_canonical(f1, HERE / "nvg_frontier1_bounce_nogo_litebird_results.json")
    sym = f1.symbolic_nogo_bypass_proof()
    assert sym["all_symbolic_passed"] is True
    assert sym["negative_control_nonzero"] is True
    for branch in ("bounce_kappa_g_1_bag", "bounce_kappa_g_W0_4"):
        b = data[branch]
        assert b["all_scales_ghost_and_gradient_free"] is True
        assert b["global_Q_S_min"] > 1.0
        assert b["global_cs2_eff_min"] > 0.2
        assert b["max_mode_wronskian_err"] < 1.0e-7


def test_frontier2_superheavy_island() -> None:
    data = _load_and_check_canonical(f2, HERE / "nvg_frontier2_superheavy_island_results.json")
    assert data["k_fin_nuc"] == 0
    assert data["dominant_N184_closure_by_delta_2p"]["Z"] == 120
    assert data["dominant_N184_closure_by_sp_gap"]["Z"] == 120
    assert data["convergence_and_identities"]["max_eig_vs_direct_MeV_per_A"] < 1.0e-3
    assert data["convergence_and_identities"]["Z120_N184_Rmax_22_vs_25_dBA_MeV"] < 1.0e-3
    assert len(data["rmf_superheavy_comparison"]) == 6


def test_frontier3_hyperons_and_full_gr_fmodes() -> None:
    data = _load_and_check_canonical(f3, HERE / "nvg_frontier3_hyperons_fullgr_fmodes_results.json")
    ak = data["part_b_full_gr_fmodes"]["ak98_polytrope_benchmark"]
    assert 1.54 <= ak["nu_f_GR_kHz"] <= 1.61
    assert 0.26 <= ak["tau_f_GR_s"] <= 0.34
    assert ak["breit_wigner_fit_R2"] > 0.999
    # Live check of AK98 polytrope GR solver
    ak_live = f3.ak98_polytrope_benchmark()
    assert abs(ak_live["nu_f_GR_kHz"] - ak["nu_f_GR_kHz"]) < 1.0e-5
    for row in data["part_b_full_gr_fmodes"]["nvg_bridge8_gr_fmodes"]:
        assert row["breit_wigner_fit_R2"] > 0.999
        assert row["fLove_rel_dev_percent"] < 3.0
        if row["cowling_overestimate_percent"] is not None:
            assert 15.0 <= row["cowling_overestimate_percent"] <= 32.0
    assert data["part_a_hyperon_puzzle"]["g1_mode_jump_at_1_6_Msun_Hz"]["jump_Hz"] > 100.0


def test_frontier4_hayward_qnm_shadow_lisa() -> None:
    ok, errs = f4.validate_artifact(HERE / "nvg_frontier4_hayward_qnm_shadow_lisa_results.json")
    assert ok and not errs
    td_half = f4.hayward_time_domain_qnm(0.5)
    wkb_half = f4.hayward_wkb6_pade33(0.5)
    assert abs(td_half["omega_R_td"] - wkb_half["omega_R_wkb3"]) / td_half["omega_R_td"] < 0.03


def test_frontier5_hades_spectral_and_viscosity() -> None:
    data = _load_and_check_canonical(f5, HERE / "nvg_frontier5_hades_spectral_dileptons_results.json")
    rpa = data["real_time_5x5_rpa_sweep"]
    assert rpa["max_ward_rel_err"] < 1.0e-12
    assert rpa["min_ph_only_control_ward_err"] > 1.0e-2
    assert rpa["max_direct_vs_schur_err"] < 1.0e-12
    assert data["dilepton_emission_HADES_1_5n0"]["rate_ratio_at_820MeV"] > 10.0


def test_frontier6_nvg_bench_scorecard() -> None:
    data = _load_and_check_canonical(f6, HERE / "nvg_frontier6_bench_scorecard_results.json")
    assert len(data["scorecard"]) == 6
    by_m = {r["model"]: r for r in data["scorecard"]}
    assert by_m["NVG-Bridge8"]["gates_passed"] == 10
    for name in ("NL3", "FSUGold", "IU-FSU", "FSUGold2", "FSUGarnet"):
        assert by_m["NVG-Bridge8"]["gates_passed"] > by_m[name]["gates_passed"]
    spec = nvg_bench.get_builtin_model("NVG-Bridge8")
    assert spec.k_fin_nuc == 0
