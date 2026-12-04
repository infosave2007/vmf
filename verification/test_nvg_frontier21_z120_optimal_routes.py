"""Regression tests for Frontier 21 (Z=120 optimal synthesis routes, oriented 249Cf, MNT deficit)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"


def test_frontier21_z120_optimal_synthesis_routes() -> None:
    path = VER / "nvg_frontier21_z120_optimal_synthesis_routes_results.json"
    assert path.is_file(), f"Missing artifact: {path}"
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["evidence_weight"] == 0.0
    assert d["observed_likelihood"] is None
    assert d["k_fin_nuc"] == 0
    assert d["gates"]["all_gates_passed"] is True

    part_a = d["part_a_ten_route_comparison"]
    assert len(part_a["routes"]) == 10
    assert "48Ca+257Fm" in part_a["ranking_by_cross_section_fb"][0]
    assert "50Ti+249Cf" in part_a["ranking_by_realistic_events_per_day"][0]
    assert part_a["cold_fusion_route"]["peak_sigma_opt_fb"] < 1.0e-4

    part_b = d["part_b_oriented_249Cf_belly_vs_tip"]
    nom = part_b["prolate_alpha_elongation_scans"][1]
    assert nom["B_belly_MeV"] > nom["B_tip_MeV"] + 15.0
    assert nom["E42_summary"]["belly_vs_iso"] < 0.7
    assert nom["E54_summary"]["belly_vs_iso"] > 1.2
    assert nom["E54_summary"]["belly_to_tip_ratio"] > 2.5
    sph = part_b["spherical_negative_control"]
    assert abs(sph["E42_summary"]["belly_vs_iso"] - 1.0) < 1.0e-9
    assert abs(sph["E54_summary"]["tip_vs_iso"] - 1.0) < 1.0e-9

    assert d["part_c_mnt_pb208_sink_audit"]["all_pairs_proton_deficient"] is True
