"""Regression test suite for Cycle 9 Frontiers 15-20 (strict SPEC-v2 zero-evidence)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))


def _check_spec_v2(path: Path) -> dict:
    assert path.is_file(), f"Missing artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    assert data["gates"]["all_gates_passed"] is True, f"{path.name} failed gates: {data['gates']}"
    return data


def test_frontier15_baby_universe_israel_larged() -> None:
    d = _check_spec_v2(VER / "nvg_frontier15_baby_universe_israel_larged_results.json")
    bgg = d["part_a_israel_baby_universe"]["thin_wall_QCD_benchmark"]
    assert abs(bgg["tilde_M_baby"] - 0.5) < 1.0e-10
    assert bgg["M_baby_Msun"] < d["nvg_vacuum_scales"]["M_crit_Hayward_Msun"]
    part_b = d["part_b_entropy_cycle_vs_branching_tree"]
    assert part_b["linear_tolman_strictly_periodic"] is False
    assert part_b["branching_tree_satisfies_global_GSL_with_local_reset"] is True
    part_c = d["part_c_large_d_and_spectral_flow"]
    assert part_c["unit_ball_peak_D"] == 5
    assert abs(part_c["spectral_dimension_flow"][0]["d_s_cuscuton_z3"] - 2.0) < 1.0e-3
    assert abs(part_c["spectral_dimension_flow"][-1]["d_s_cuscuton_z3"] - 4.0) < 1.0e-3


def test_frontier16_kerr_hayward_ergoregion_stability() -> None:
    d = _check_spec_v2(VER / "nvg_frontier16_kerr_hayward_ergoregion_stability_results.json")
    assert 1.90 < d["M_ergoregion_onset_Msun"] < 2.00
    assert d["negative_controls"]["subcritical_1_50_Msun"]["has_ergoregion"] is False
    assert d["negative_controls"]["horizonful_10_0_Msun_a09"]["stable_against_ergoregion_instability"] is True
    assert d["max_wronskian_rel_err"] < 1.0e-4
    # Confirm unquenched trapped superradiant instability for mass-gap remnants >= 2.6 M_sun
    m5 = next(r for r in d["mass_gap_instability_audits"] if abs(r["M_Msun"] - 5.0) < 1e-6)
    assert m5["unquenched_regular_core_mode"]["is_unstable_omega_I_gt_0"] is True
    assert 0.0 < m5["superradiance_scalar_s0"]["A_crit_min_core_absorption"] < 1.0


def test_frontier17_pns_supernova_neutrino_burst() -> None:
    d = _check_spec_v2(VER / "nvg_frontier17_pns_supernova_neutrino_burst_results.json")
    assert d["k_fin_nuc"] == 0
    assert all(s["monotone_and_causal"] for s in d["pns_sequences"])
    sn = d["sn1987a_binding_energy_audit"]
    assert 1.5 <= sn["E_bind_1_40_1e53_erg"] <= 4.5
    assert d["second_neutrino_burst_audit"]["second_qcd_bounce_predicted"] is False


def test_frontier18_bns_postmerger_gw170817() -> None:
    d = _check_spec_v2(VER / "nvg_frontier18_bns_postmerger_gw170817_results.json")
    assert d["k_fin_nuc"] == 0
    assert d["gw170817_zero_refit_stars"]["Lambda_tilde_q1_0"] <= 720.0
    thres0 = d["prompt_collapse_thresholds"][0]
    assert thres0["GW170817_survives_prompt_collapse"] is True
    assert thres0["GW190425_prompt_collapse"] is True
    assert 2.1 < d["postmerger_gw_predictions"]["f_peak_GW170817_137_137_kHz"] < 3.0


def test_frontier19_desi_w0wa_s8_cuscuton() -> None:
    d = _check_spec_v2(VER / "nvg_frontier19_desi_w0wa_s8_cuscuton_results.json")
    nt = d["neutrino_tension_audit"]
    assert nt["DESI_DR2_LCDM_pull_sigma"] > 2.4
    assert nt["DESI_DR2_w0waCDM_pull_sigma"] < 1.0
    assert d["background_models_bao_cmb"]["NVG_Thawing_theta_ODE"]["strictly_non_phantom"] is True
    c4 = next(c for c in d["exact_gr_growth_and_s8_cases"] if c["case"] == "Case4_Joint_Cuscuton_w0wa_plus_PBH_Drag")
    assert abs(c4["S8"] - 0.785) < 0.01


def test_frontier20_z120_synthesis_cross_sections() -> None:
    d = _check_spec_v2(VER / "nvg_frontier20_z120_synthesis_cross_sections_results.json")
    assert d["k_fin_nuc"] == 0
    assert 200.0 <= d["benchmarks"]["Og294_48Ca_249Cf"]["peak_sigma_3n_fb"] <= 1500.0
    assert d["benchmarks"]["shell_stabilization_gain_decades_Og294"] > 2.0
    assert d["benchmarks"]["shell_stabilization_gain_decades_Z120"] > 3.5
    ranked = d["z120_ranked_synthesis_reactions"]
    assert len(ranked) == 4 and all(r["Z_CN"] == 120 for r in ranked)
    assert ranked[0]["peak_sigma_opt_fb"] >= ranked[-1]["peak_sigma_opt_fb"]
