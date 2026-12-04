"""Regression test suite for Cycle 10 Frontiers 22-26 (strict SPEC-v2 zero-evidence)."""
from __future__ import annotations

import json
import math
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


def test_frontier22_hayward_hawking_page_remnants() -> None:
    d = _check_spec_v2(VER / "nvg_frontier22_hayward_hawking_page_remnants_results.json")
    sc = d["nvg_hayward_scales"]
    assert 1.90 < sc["M_crit_Msun"] < 2.00
    assert abs(sc["r_plus_extremal_km"] - math.sqrt(3.0) * sc["ell_NVG_km"]) < 1.0e-9
    assert abs(sc["M_Davies_numeric_Msun"] / sc["M_Davies_analytic_Msun"] - 1.0) < 1.0e-4
    assert sc["C_V_below_Davies_J_K"] > 0.0 and sc["C_V_above_Davies_J_K"] < 0.0

    ev = d["evaporation_and_page_curve"]
    hay = ev["NVG_Hayward"]
    sw = ev["Schwarzschild_negative_control"]
    assert hay["final_M_Msun"] > sc["M_crit_Msun"]
    assert hay["final_S_Page_over_S_BH0"] > 0.05
    assert sw["final_S_Page_over_S_BH0"] < 1.0e-3
    assert all((not r["has_horizon"]) and r["T_H_K"] == 0.0 for r in d["pbh_horizonless_zero_hawking_window"])


def test_frontier23_th229_nuclear_clock_vacuum_drift() -> None:
    d = _check_spec_v2(VER / "nvg_frontier23_th229_nuclear_clock_vacuum_drift_results.json")
    assert d["negative_controls"]["uniform_scale_invariance_shift"] == 0.0
    assert d["negative_controls"]["zero_K_coupling_shift"] == 0.0
    th = d["theta_dm_oscillation_audit"]
    assert 25.0 < th["oscillation_2f_theta_GHz"] < 26.0
    assert th["orders_below_1e_21_clock_reach"] > 10.0
    de = d["desi_w0wa_vacuum_drift_audit"]
    assert de["canonical_NVG_Th229_drift_yr_inv"] < 1.0e-45
    assert de["Th229_improvement_factor_over_atomic"] > 1.0e4


def test_frontier24_bmv_entanglement_penrose_diosi() -> None:
    d = _check_spec_v2(VER / "nvg_frontier24_bmv_entanglement_penrose_diosi_results.json")
    b2 = d["bmv_benchmarks"]["standard_2s"]
    bpi = d["bmv_benchmarks"]["maximal_Bell_pi_phase"]
    assert b2["delta_phi_BMV_rad"] > 0.20
    assert b2["NVG_quantum_constraint"]["S_CHSH_max"] > 2.01
    assert abs(bpi["NVG_quantum_constraint"]["S_CHSH_max"] - 2.0 * math.sqrt(2.0)) < 1.0e-6
    assert bpi["classical_LOCC_negative_control"]["concurrence"] == 0.0
    assert bpi["classical_LOCC_negative_control"]["S_CHSH_max"] <= 2.0 + 1.0e-12
    assert b2["backgrounds_and_NVG_Yukawa"]["U1B_Yukawa_exp_factor"] == 0.0
    assert d["lngs_gran_sasso_audit"]["unitary_NVG_passes_LNGS"] is True
    assert d["lngs_gran_sasso_audit"]["proton_scale_DP_excluded_by_LNGS"] is True


def test_frontier25_beyond_z120_end_periodic_table_rprocess() -> None:
    d = _check_spec_v2(VER / "nvg_frontier25_beyond_z120_end_periodic_table_rprocess_results.json")
    assert d["k_fin_nuc"] == 0
    rx = d["synthesis_coulomb_cliff_Z120_to_Z124"]
    z120 = next(r for r in rx if r["Z_CN"] == 120)
    z122 = max((r for r in rx if r["Z_CN"] == 122), key=lambda x: x["peak_sigma_opt_fb"])
    z124 = max((r for r in rx if r["Z_CN"] == 124), key=lambda x: x["peak_sigma_opt_fb"])
    assert z120["peak_sigma_opt_fb"] > z122["peak_sigma_opt_fb"] > z124["peak_sigma_opt_fb"] > 0.0
    assert d["ldm_negative_controls"]["Z122_shell_gain_decades"] > 1.0
    rp = d["bns_rprocess_n184_fission_cycling"]
    assert 92 <= rp["Z_fission_wall"] < 120
    assert rp["can_BNS_rprocess_reach_Z120"] is False


def test_frontier26_magnetar_qpos_crust_mountains_cw() -> None:
    d = _check_spec_v2(VER / "nvg_frontier26_magnetar_qpos_crust_mountains_cw_results.json")
    assert d["k_fin_nuc"] == 0
    nc = d["negative_control_fluid_crust"]["observables"]
    assert nc["nu_n0_l"]["2"] == 0.0 and nc["epsilon_max_UCB"] == 0.0 and nc["B_break_G"] == 0.0
    win = d["winner_elastic_crust_1_4_Msun"]["observables_sigma0p1_normal"]
    assert 15.0 <= win["nu_n0_l"]["2"] <= 45.0
    assert 400.0 <= win["nu_n1_l2_Hz"] <= 1200.0
    assert 1.0e-7 <= win["epsilon_max_UCB"] <= 1.0e-4
    assert 1.0e-8 <= win["epsilon_max_Gittins_soft"] <= 1.0e-5
    assert 3.0e14 <= win["B_break_G"] <= 1.0e16
    assert len(d["pulsar_continuous_gw_audit"]) == 4
