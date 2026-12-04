"""Regression test suite for Cycle 8 Frontiers 7-14 (strict SPEC-v2 zero-evidence)."""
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


def test_frontier7_1p1d_echo_comb_and_kerr_hayward() -> None:
    d = _check_spec_v2(VER / "nvg_frontier7_echo_comb_1p1d_results.json")
    assert 1.90 < d["M_crit_static_Msun"] < 2.00
    assert d["horizonful_negative_control"]["n_late_echoes"] == 0
    assert all(r["n_late_echoes"] >= 2 and r["R_eff_emergent"] > 0.2 for r in d["echo_comb_1p1d_scans"])
    assert d["kerr_hayward_spin_thresholds"][-1]["M_crit_Msun_at_ell_NVG"] > d["M_crit_static_Msun"]


def test_frontier8_cosmological_muhz_comb() -> None:
    d = _check_spec_v2(VER / "nvg_frontier8_cosmological_gw_comb_muares_results.json")
    assert d["nucleation_summary"]["T_star_MeV"] > 250.0
    assert abs(d["nucleation_summary"]["derrick_virial_rel_err"]) < 1.0e-2
    assert d["nucleation_summary"]["beta_over_H"] > 50.0
    assert d["detector_confrontation"]["PTA_null_confirmed"] is True
    assert d["detector_confrontation"]["muAres_detectable"] is True


def test_frontier9_su3_hyperons_sigma_star() -> None:
    d = _check_spec_v2(VER / "nvg_frontier9_su3_hyperon_sigma_star_results.json")
    stab = d["stabilized_2_08_branch"]
    assert stab is not None and stab["M_max_Msun"] >= 2.08
    assert stab["Lambda_1_4"] <= 580.0 and stab["causal_up_to_Mmax"] is True


def test_frontier10_deformed_superheavy_fission() -> None:
    d = _check_spec_v2(VER / "nvg_frontier10_deformed_superheavy_fission_results.json")
    assert d["k_fin_nuc"] == 0
    assert d["Og294_rms_Q_alpha_deformed_MeV"] < d["Og294_rms_Q_alpha_spherical_MeV"]
    assert d["optimal_Z120_synthesis_target"]["Z"] == 120
    assert d["optimal_Z120_synthesis_target"]["fission_margin_decades"] > 5.0


def test_frontier11_gr_cooling_and_cas_a() -> None:
    d = _check_spec_v2(VER / "nvg_frontier11_ns_cooling_cas_a_results.json")
    m14 = next(s for s in d["cooling_sequences"] if abs(s["M_Msun"] - 1.40) < 1e-6)
    m204 = next(s for s in d["cooling_sequences"] if abs(s["M_Msun"] - 2.04) < 1e-6)
    assert m14["has_direct_Urca"] is False
    assert m204["has_direct_Urca"] is True


def test_frontier12_rmode_window_and_vela_glitches() -> None:
    d = _check_spec_v2(VER / "nvg_frontier12_rmode_window_glitches_results.json")
    assert all(r["clears_716Hz_J1748"] for r in d["kepler_breakup_limits"])
    assert d["vela_glitch_entrainment_audit"]["max_tolerated_neutron_entrainment_m_star_over_m"] >= 2.5


def test_frontier13_polyakov_lattice_crossover() -> None:
    d = _check_spec_v2(VER / "nvg_frontier13_polyakov_lattice_crossover_results.json")
    assert 145.0 <= d["T_pc_MeV"] <= 175.0
    assert d["low_T_invariance_check_30MeV"]["Phi"] < 1.0e-3
    assert d["critical_endpoint"]["mu_B_CEP_MeV"] is not None


def test_frontier14_unified_light_sector() -> None:
    d = _check_spec_v2(VER / "nvg_frontier14_neutrino_axion_light_sector_results.json")
    assert 55.0 < d["neutrino_theta_seesaw_NO"]["Sigma_m_nu_meV"] < 62.0
    assert 12.0 < d["theta_haloscope_protocol"]["f_theta_GHz"] < 13.6
    assert 1.0e-7 < d["superradiance_pbh_window"]["M_PBH_mid_Msun_alpha041"] < 1.0e-5
