"""Regression test suite for Cycle 12 Frontiers 30-33 (strict SPEC-v2 zero-evidence)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VER = ROOT / "verification"
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_spec_v2(json_path: Path, py_path: Path) -> dict:
    assert json_path.is_file(), f"Missing artifact: {json_path}"
    assert py_path.is_file(), f"Missing source script: {py_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["evidence_weight"] == 0.0
    assert data["observed_likelihood"] is None
    assert data["gates"]["all_gates_passed"] is True, f"{json_path.name} failed gates: {data['gates']}"
    assert data["source_sha256"] == _sha256(py_path), f"Stale source_sha256 in {json_path.name}"
    return data


def test_frontier30_jwst_highz_galaxies_and_bh_seeds() -> None:
    d = _check_spec_v2(
        VER / "nvg_frontier30_jwst_highz_galaxies_bh_seeds_audit_results.json",
        VER / "nvg_frontier30_jwst_highz_galaxies_bh_seeds_audit.py",
    )
    fig = VER / "fig_frontier30_jwst_highz_boost.png"
    assert fig.is_file()
    assert d["figure_sha256"] == _sha256(fig)
    assert d["identity_negative_control_max_err"] < 1.0e-12

    b2pi = d["boost_vs_lcdm"]["nvg_27e_c6_2pi"]
    assert b2pi["z10"]["1e11"]["boost_ratio"] > 2.5
    assert b2pi["z12"]["1e11"]["boost_ratio"] > 4.0
    assert b2pi["z14"]["1e11"]["boost_ratio"] > 7.0
    assert d["late_S8_highz_decoupling"]["z10"]["Omega_DE_z"] < 0.005

    smbh = d["smbh_seed_audit"]
    assert abs(smbh["zero_accretion_control_M_Msun"] - 1.94) < 1.0e-12
    uhz = smbh["targets"]["UHZ1"]["by_seed"]["O3_PBH_1p94"]
    assert uhz["reaches_at_fEdd_1p0"] is False
    assert uhz["required_f_Edd_eps0p10"] > 2.0


def test_frontier31_chi_sidm_core_cusp_bullet_gce() -> None:
    d = _check_spec_v2(
        VER / "nvg_frontier31_chi_sidm_core_cusp_bullet_gce_audit_results.json",
        VER / "nvg_frontier31_chi_sidm_core_cusp_bullet_gce_audit.py",
    )
    pa = d["part_a_sidm_scattering"]
    neg = pa["negative_controls"]
    assert neg["zero_coupling_cm2_g"] == 0.0
    assert neg["perturbative_born_rel_err"] < 0.01

    w120 = pa["W0_locked_eta1p20_highlight"]
    assert w120["passes_bullet_cluster"] is True
    assert w120["solves_dwarf_core_cusp"] is False
    assert w120["by_velocity"]["v_4000_kms"]["exact_np_cm2_g"] < 0.05
    assert any(r["joint_core_cusp_and_bullet"] for r in pa["light_mediator_counterfactual_alpha0p02"])

    pb = d["part_b_gce_and_cmb_annihilation"]
    assert pb["symmetric_swave_thermal_relic"]["allowed_by_Planck_CMB"] is False
    assert pb["asymmetric_F29_mesogenesis_chi"]["allowed_by_Planck_CMB_and_dSph"] is True
    assert pb["asymmetric_F29_mesogenesis_chi"]["explains_Fermi_LAT_1to3GeV_GCE"] is False


def test_frontier32_bbn_neutron_decay_and_lithium() -> None:
    d = _check_spec_v2(
        VER / "nvg_frontier32_bbn_neutron_decay_lithium_audit_results.json",
        VER / "nvg_frontier32_bbn_neutron_decay_lithium_audit.py",
    )
    ref = d["bbn_cases"]["Ref_BBN_zero_control"]
    assert abs(ref["Y_p"] - 0.24709) < 1.0e-12
    assert d["freezeout_and_bottleneck"]["delta_Neff_preQCD_theta"] < 0.035

    nvg27e = d["bbn_cases"]["NVG_27E_c6_2pi_bottle_878p4"]
    assert abs(nvg27e["pulls_sigma"]["Y_p_vs_Aver21"]) < 0.75
    assert 1.0 < abs(nvg27e["pulls_sigma"]["D_H_with_theory_err_LUNA"]) < 2.2

    li = d["lithium_and_glueball_audit"]
    assert li["solves_cosmological_7Li_problem"] is False
    assert li["nvg_27e_7Li_over_Spite_factor"] > 2.9
    assert li["disrupts_BBN"] is False


def test_frontier33_cosmic_birefringence_and_c6_oneloop() -> None:
    d = _check_spec_v2(
        VER / "nvg_frontier33_cosmic_birefringence_and_c6_oneloop_audit_results.json",
        VER / "nvg_frontier33_cosmic_birefringence_and_c6_oneloop_audit.py",
    )
    pa = d["part_a_cosmic_birefringence"]
    assert pa["negative_control_xi_0"]["f_at_z100"] > 0.50
    assert pa["qcd_theta_washout_negative_control"]["m_theta_over_H_recomb"] > 1.0e20
    assert pa["qcd_theta_washout_negative_control"]["explains_cosmic_birefringence"] is False

    b27e = pa["nvg_27e_c6_2pi"]
    assert b27e["zero_CS_coupling_control_deg"] == 0.0
    assert 0.05 < b27e["required_c_phi_gamma_for_0p30deg"] < 0.35
    assert b27e["abs_beta_reio_over_beta_rec"] < 0.02

    pb = d["part_b_c6_one_loop_topological_audit"]
    assert pb["weak_1loop_1_over_16pi2"] < 0.01
    assert pb["rel_diff_2pi_vs_27D_fit"] < 0.15
    assert pb["first_principles_nonperturbative_derivation_closed"] is False
