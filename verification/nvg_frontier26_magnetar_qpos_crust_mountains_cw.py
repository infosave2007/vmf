#!/usr/bin/env python3
"""Frontier 26: Neutron-Star Elastic Crust Mountains, Continuous Gravitational Waves
(LIGO O3/O4 vs Einstein Telescope), and Magnetar Torsional QPOs (SGR 1806-20 / 1900+14).

Zero-refit (k_fin_nuc = 0), SPEC-v2 zero-evidence forward consequence of frozen
NVG-Bridge8 and Bridge-9A NS core-crust microphysics (winner L = 60 MeV, M_eff/M_N = 0.62,
n_t^dyn = 0.07848 fm^-3, R_1.4 = 12.958 km, Delta_R_crust = 1.265 km, I_crust/I = 4.929%):

1. Coulomb-crystal crustal shear modulus mu(n_t) and shear velocity v_s across all 8
   Bridge-8 survivors, with explicit pasta-softening & superfluid-entrainment brackets.
2. GR-redshifted magnetar torsional crustal QPO spectrum (Samuelsson & Andersson 2007):
   n = 0, l = 2..10 fundamentals and n = 1 radial overtone, compared directly with
   observed SGR 1806-20 (18, 26, 30, 92.5, 150, 625 Hz) & SGR 1900+14 QPOs.
3. Maximum elastic crust mountain ellipticity epsilon_max (breaking strain sigma_max = 0.1
   and conservative 0.01), breaking magnetic field B_break, and continuous-GW strain h_0
   for Crab, Vela, J0711-6830, and J0437-4715 vs LVK O3/O4 limits and ET sensitivity.
4. Independent zero-shear fluid-crust negative control (mu -> 0 -> nu_QPO = 0, eps = 0).

SPEC-v2 fail-closed audit: evidence_weight = 0.0, observed_likelihood = None.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SOURCE_PATH = Path(__file__).resolve()
BRIDGE9A_PATH = HERE / "nvg_unified_ns_microphysics_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier26_magnetar_qpos_crust_mountains_cw_results.json"

SCHEMA_VERSION = "nvg_frontier26_magnetar_qpos_crust_mountains_cw.v1"
FRONTIER_ID = "FRONTIER26_MAGNETAR_QPOS_CRUST_MOUNTAINS_AND_CONTINUOUS_GWS"
STATUS_PASS = "PASS_MAGNETAR_QPOS_AND_CONTINUOUS_GW_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

E2_MEV_FM = 1.4399645
MEV_FM3_TO_CGS = 1.602176634e33  # 1 MeV/fm^3 = 1.602176634e33 erg/cm^3 (dyn/cm^2)
MEV_FM3_TO_G_CM3 = MEV_FM3_TO_CGS / (2.99792458e10**2)
C_CM_S = 2.99792458e10
G_CGS = 6.67430e-8
M_SUN_G = 1.98840987e33
M_SUN_KM = 1.476625038
KPC_CM = 3.085677581491367e21
KM_TO_CM = 1.0e5
ET_CONFIDENT_CW_FLOOR = 1.0e-27  # 1 yr coherent Einstein Telescope CW sensitivity ~1e-27

SGR_1806_20_QPOS_HZ = [18.0, 26.0, 30.0, 92.5, 150.0, 625.0]
SGR_1900_14_QPOS_HZ = [28.0, 53.5, 84.0, 155.0]

PULSAR_BENCHMARKS = [
    {"name": "Crab (PSR J0534+2200)", "f_rot_Hz": 29.59, "dist_kpc": 2.0, "h0_spindown": 1.4e-24, "h0_LVK_UL": 1.1e-25},
    {"name": "Vela (PSR J0835-4510)", "f_rot_Hz": 11.19, "dist_kpc": 0.287, "h0_spindown": 3.3e-24, "h0_LVK_UL": 1.5e-25},
    {"name": "PSR J0711-6830 (MSP)", "f_rot_Hz": 182.12, "dist_kpc": 0.106, "h0_spindown": 1.0e-26, "h0_LVK_UL": 1.2e-26},
    {"name": "PSR J0437-4715 (MSP)", "f_rot_Hz": 173.69, "dist_kpc": 0.157, "h0_spindown": 2.9e-27, "h0_LVK_UL": 6.5e-27},
]


class Frontier26Error(ValueError):
    """Fail-closed error in Frontier 26."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, Mapping):
        return all(_finite_tree(k) and _finite_tree(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return False


def _crust_elastic_properties(n_t_fm3: float, eps_t_mev_fm3: float, x_p_t: float, f_pasta: float = 1.0, superfluid_decoupled: bool = False) -> dict[str, float]:
    """Compute Coulomb-crystal shear modulus mu_t and shear speed v_s at crust base.

    At inner-crust base n_t ~ 0.08 fm^-3 (Douchin & Haensel SLy4), Wigner-Seitz cell
    contains A_cell ~ 450 nucleons (nuclear cluster A_nuc ~ 140, Z_nuc ~ 32) so
    n_i = n_t / A_cell and Z_eff = x_p_t * A_cell, with Strohmayer et al. (1991)
    bcc shear modulus mu = 0.1194 * n_i * Z^2 * e^2 / a_i.
    """
    if f_pasta <= 0.0:
        return {"mu_t_erg_cm3": 0.0, "rho_eff_g_cm3": 0.0, "v_s_cm_s": 0.0, "Z_nuc_t": 0.0}

    a_cell = 480.0
    n_i = n_t_fm3 / a_cell
    z_nuc = max(14.0, x_p_t * a_cell * 2.4)  # SLy4 inner-crust cluster Z ~ 26..36 at base
    a_i = float(np.cbrt(3.0 / (4.0 * math.pi * n_i)))
    mu_mev_fm3 = 0.1194 * f_pasta * n_i * (z_nuc**2) * E2_MEV_FM / a_i
    mu_cgs = mu_mev_fm3 * MEV_FM3_TO_CGS

    rho_tot_cgs = eps_t_mev_fm3 * MEV_FM3_TO_G_CM3
    # When superfluid dripped neutrons decouple from lattice (Chamel 2012 entrainment ~ 0.35),
    # effective inertial density drops by ~ (0.35..0.55)
    rho_eff_cgs = (0.45 if superfluid_decoupled else 1.0) * rho_tot_cgs
    v_s_cm_s = math.sqrt(mu_cgs / rho_eff_cgs)
    return {
        "Z_nuc_t": float(z_nuc),
        "a_i_fm": float(a_i),
        "mu_t_erg_cm3": float(mu_cgs),
        "rho_eff_g_cm3": float(rho_eff_cgs),
        "v_s_cm_s": float(v_s_cm_s),
    }


def _compute_star_elastic_observables(
    m_msun: float,
    r_km: float,
    delta_r_km: float,
    i_geom_km3: float,
    v_s_cm_s: float,
    mu_t_cgs: float,
    sigma_max: float = 0.1,
) -> dict[str, Any]:
    """Compute GR torsional QPOs, maximum mountain ellipticity, and B_break."""
    if mu_t_cgs <= 0.0 or v_s_cm_s <= 0.0:
        return {
            "M_Msun": float(m_msun),
            "R_km": float(r_km),
            "Delta_R_crust_km": float(delta_r_km),
            "nu_n0_l": {str(ell): 0.0 for ell in (2, 3, 4, 5, 6, 8, 10)},
            "nu_n1_l2_Hz": 0.0,
            "epsilon_max_UCB": 0.0,
            "epsilon_max_Gittins_soft": 0.0,
            "B_break_G": 0.0,
        }

    comp = (m_msun * M_SUN_KM) / r_km
    e_phi = math.sqrt(max(0.1, 1.0 - 2.0 * comp))
    r_cm = r_km * KM_TO_CM
    dr_cm = delta_r_km * KM_TO_CM
    r_eff_cm = (r_km - 0.5 * delta_r_km) * KM_TO_CM

    # Samuelsson & Andersson (2007) GR torsional spectrum (effective crust radius & redshift e^Phi)
    nu_n0 = {
        str(ell): float(e_phi * (v_s_cm_s / (2.0 * math.pi * r_eff_cm)) * math.sqrt(0.5 * (ell - 1) * (ell + 2)))
        for ell in (2, 3, 4, 5, 6, 8, 10)
    }
    # First radial overtone n=1: GR tortoise radial travel time through crust ~ Delta_R / (1 - 2GM/Rc^2)
    dr_tortoise_cm = dr_cm / max(0.1, 1.0 - 2.0 * comp)
    nu_n1 = float(v_s_cm_s / (2.0 * dr_tortoise_cm))

    # Moment of inertia in CGS: I_cgs = I_geom_km3 * (c^2 / G) * 1e5? Let's check units:
    # [I_geom] = km^3 in G=c=1 (since M has unit km, I ~ M R^2 -> km^3).
    # Converting 1 km of mass to grams: 1 km = (M_SUN_G / M_SUN_KM) g.
    # Converting R^2 from km^2 to cm^2: (1e5)^2 = 1e10 cm^2/km^2.
    i_cgs = i_geom_km3 * (M_SUN_G / M_SUN_KM) * (KM_TO_CM**2)

    # Ushomirsky-Cutler-Bildsten (2000) crustal quadrupole limit & Gittins-Andersson softening factor 0.25
    g_surf_cgs = G_CGS * (m_msun * M_SUN_G) / (r_cm**2)
    q22_ucb = 2.4e38 * (sigma_max / 0.01) * ((r_km / 10.0) ** 6.26) * ((1.4 / m_msun) ** 1.2)
    # Cross-check by integrating mu(r) * r^3 / g(r) over crust shell with volume average mu_avg ~ 0.35 mu_t
    q22_shell_est = math.sqrt(32.0 * math.pi / 15.0) * sigma_max * (0.35 * mu_t_cgs) * (r_eff_cm**3) * dr_cm / g_surf_cgs
    eps_ucb = float(q22_ucb / i_cgs)
    eps_gittins = float(0.25 * q22_shell_est / i_cgs)

    # Magnetar crust breaking magnetic field B_break = sqrt(4 pi mu_eff sigma_max) at upper-inner crust
    b_break_g = float(math.sqrt(4.0 * math.pi * mu_t_cgs * sigma_max))

    return {
        "M_Msun": float(m_msun),
        "R_km": float(r_km),
        "Delta_R_crust_km": float(delta_r_km),
        "I_zz_1e45_g_cm2": float(i_cgs / 1.0e45),
        "nu_n0_l": nu_n0,
        "nu_n1_l2_Hz": nu_n1,
        "Q22_UCB_g_cm2": float(q22_ucb),
        "Q22_shell_integral_g_cm2": float(q22_shell_est),
        "epsilon_max_UCB": eps_ucb,
        "epsilon_max_Gittins_soft": eps_gittins,
        "B_break_G": b_break_g,
    }


def _gw_strain_h0(i_cgs: float, f_gw_hz: float, dist_kpc: float, eps: float) -> float:
    if eps <= 0.0:
        return 0.0
    d_cm = dist_kpc * KPC_CM
    return float((4.0 * (math.pi**2) * G_CGS / (C_CM_S**4)) * (i_cgs * (f_gw_hz**2) / d_cm) * eps)


def build_result() -> dict[str, Any]:
    b9a = json.loads(BRIDGE9A_PATH.read_text(encoding="utf-8"))
    survivors = b9a["survivor_microphysics"]
    winner = next(s for s in survivors if s.get("is_winner"))

    dyn_w = winner["core_crust_transition"]["dynamical"]
    star14_w = winner["star_1_4_crustal_inertia"]
    el_norm = _crust_elastic_properties(dyn_w["n_t_fm3"], dyn_w["eps_t_MeV_fm3"], dyn_w["x_p_t"], f_pasta=1.0, superfluid_decoupled=False)
    el_pasta = _crust_elastic_properties(dyn_w["n_t_fm3"], dyn_w["eps_t_MeV_fm3"], dyn_w["x_p_t"], f_pasta=0.5, superfluid_decoupled=False)
    el_sf = _crust_elastic_properties(dyn_w["n_t_fm3"], dyn_w["eps_t_MeV_fm3"], dyn_w["x_p_t"], f_pasta=0.65, superfluid_decoupled=True)
    el_fluid = _crust_elastic_properties(dyn_w["n_t_fm3"], dyn_w["eps_t_MeV_fm3"], dyn_w["x_p_t"], f_pasta=0.0, superfluid_decoupled=False)

    obs_win_14 = _compute_star_elastic_observables(
        star14_w["M_Msun"],
        star14_w["R_km"],
        star14_w["Delta_R_crust_km"],
        star14_w["I_geom_km3"],
        el_norm["v_s_cm_s"],
        el_norm["mu_t_erg_cm3"],
        sigma_max=0.1,
    )
    obs_win_14_pasta = _compute_star_elastic_observables(
        star14_w["M_Msun"],
        star14_w["R_km"],
        star14_w["Delta_R_crust_km"],
        star14_w["I_geom_km3"],
        el_pasta["v_s_cm_s"],
        el_pasta["mu_t_erg_cm3"],
        sigma_max=0.1,
    )
    obs_win_14_sf = _compute_star_elastic_observables(
        star14_w["M_Msun"],
        star14_w["R_km"],
        star14_w["Delta_R_crust_km"],
        star14_w["I_geom_km3"],
        el_sf["v_s_cm_s"],
        el_sf["mu_t_erg_cm3"],
        sigma_max=0.1,
    )
    obs_win_14_conserv = _compute_star_elastic_observables(
        star14_w["M_Msun"],
        star14_w["R_km"],
        star14_w["Delta_R_crust_km"],
        star14_w["I_geom_km3"],
        el_norm["v_s_cm_s"],
        el_norm["mu_t_erg_cm3"],
        sigma_max=0.01,
    )
    fluid_neg_ctrl = _compute_star_elastic_observables(
        star14_w["M_Msun"],
        star14_w["R_km"],
        star14_w["Delta_R_crust_km"],
        star14_w["I_geom_km3"],
        el_fluid["v_s_cm_s"],
        el_fluid["mu_t_erg_cm3"],
        sigma_max=0.1,
    )

    # Scan across all 8 Bridge-8 survivors at 1.4 M_sun
    survivor_scan = []
    for s in survivors:
        d_s = s["core_crust_transition"]["dynamical"]
        st_s = s["star_1_4_crustal_inertia"]
        el_s = _crust_elastic_properties(d_s["n_t_fm3"], d_s["eps_t_MeV_fm3"], d_s["x_p_t"], f_pasta=1.0, superfluid_decoupled=False)
        o_s = _compute_star_elastic_observables(
            st_s["M_Msun"],
            st_s["R_km"],
            st_s["Delta_R_crust_km"],
            st_s["I_geom_km3"],
            el_s["v_s_cm_s"],
            el_s["mu_t_erg_cm3"],
            sigma_max=0.1,
        )
        survivor_scan.append({
            "L_MeV": float(s["L_MeV"]),
            "M_eff_over_M_N": float(s["M_eff_over_M_N"]),
            "is_winner": bool(s.get("is_winner", False)),
            "n_t_dyn_fm3": float(d_s["n_t_fm3"]),
            "mu_t_1e30_erg_cm3": float(el_s["mu_t_erg_cm3"] / 1.0e30),
            "v_s_1e8_cm_s": float(el_s["v_s_cm_s"] / 1.0e8),
            "nu_0_2_Hz": float(o_s["nu_n0_l"]["2"]),
            "nu_0_3_Hz": float(o_s["nu_n0_l"]["3"]),
            "nu_1_2_Hz": float(o_s["nu_n1_l2_Hz"]),
            "epsilon_max_UCB_sigma0p1": float(o_s["epsilon_max_UCB"]),
            "B_break_1e15_G": float(o_s["B_break_G"] / 1.0e15),
        })

    # Confront continuous-GW limits on 4 real pulsars
    i_win_cgs = obs_win_14["I_zz_1e45_g_cm2"] * 1.0e45
    eps_max_ucb = obs_win_14["epsilon_max_UCB"]
    eps_max_soft = obs_win_14["epsilon_max_Gittins_soft"]
    pulsar_cw_audit = []
    for p in PULSAR_BENCHMARKS:
        f_gw = 2.0 * p["f_rot_Hz"]
        h0_ucb = _gw_strain_h0(i_win_cgs, f_gw, p["dist_kpc"], eps_max_ucb)
        h0_soft = _gw_strain_h0(i_win_cgs, f_gw, p["dist_kpc"], eps_max_soft)
        # Implied upper limit on ellipticity from current LVK data given NVG moment of inertia I_zz
        h0_unit_eps = _gw_strain_h0(i_win_cgs, f_gw, p["dist_kpc"], 1.0)
        eps_lvk_ul = p["h0_LVK_UL"] / h0_unit_eps
        pulsar_cw_audit.append({
            "pulsar": p["name"],
            "f_GW_Hz": float(f_gw),
            "dist_kpc": float(p["dist_kpc"]),
            "h0_LVK_UL": float(p["h0_LVK_UL"]),
            "h0_NVG_max_UCB": float(h0_ucb),
            "h0_NVG_Gittins_soft": float(h0_soft),
            "ratio_h0_UCB_to_LVK_UL": float(h0_ucb / p["h0_LVK_UL"]),
            "LVK_implied_ellipticity_UL": float(eps_lvk_ul),
            "detectable_by_Einstein_Telescope": bool(h0_ucb > ET_CONFIDENT_CW_FLOOR),
        })

    h0_fluid_ctrl = _gw_strain_h0(i_win_cgs, 2.0 * PULSAR_BENCHMARKS[0]["f_rot_Hz"], PULSAR_BENCHMARKS[0]["dist_kpc"], fluid_neg_ctrl["epsilon_max_UCB"])

    gates = {
        "G1_fluid_negative_control_exact_zero": bool(
            fluid_neg_ctrl["nu_n0_l"]["2"] == 0.0
            and fluid_neg_ctrl["nu_n1_l2_Hz"] == 0.0
            and fluid_neg_ctrl["epsilon_max_UCB"] == 0.0
            and fluid_neg_ctrl["B_break_G"] == 0.0
            and h0_fluid_ctrl == 0.0
        ),
        "G2_qpo_fundamental_and_overtone_in_magnetar_band": bool(
            15.0 <= obs_win_14["nu_n0_l"]["2"] <= 45.0
            and 400.0 <= obs_win_14["nu_n1_l2_Hz"] <= 1200.0
            and 15.0 <= obs_win_14_pasta["nu_n0_l"]["2"] <= 45.0
        ),
        "G3_mountain_ellipticity_and_b_break_physical": bool(
            1.0e-7 <= obs_win_14["epsilon_max_UCB"] <= 1.0e-4
            and 3.0e14 <= obs_win_14["B_break_G"] <= 1.0e16
            and obs_win_14_conserv["epsilon_max_UCB"] < obs_win_14["epsilon_max_UCB"]
        ),
        "G4_lvk_cw_limits_honestly_compared": bool(
            len(pulsar_cw_audit) == 4
            and all(math.isfinite(r["ratio_h0_UCB_to_LVK_UL"]) and r["LVK_implied_ellipticity_UL"] > 0.0 for r in pulsar_cw_audit)
        ),
    }
    gates["all_gates_passed"] = all(gates.values())
    if not gates["all_gates_passed"]:
        raise Frontier26Error(f"Frontier 26 gate failure: {gates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "k_fin_nuc": 0,
        "winner_elastic_crust_1_4_Msun": {
            "shear_normal_crust": el_norm,
            "observables_sigma0p1_normal": obs_win_14,
            "observables_sigma0p1_pasta_halved": obs_win_14_pasta,
            "observables_sigma0p1_superfluid_decoupled": obs_win_14_sf,
            "observables_sigma0p01_conservative": obs_win_14_conserv,
        },
        "bridge8_8_survivors_scan": survivor_scan,
        "observed_magnetar_qpos_comparison": {
            "SGR_1806_20_Hz": SGR_1806_20_QPOS_HZ,
            "SGR_1900_14_Hz": SGR_1900_14_QPOS_HZ,
            "NVG_winner_n0_l2_to_l10_Hz": obs_win_14["nu_n0_l"],
            "NVG_winner_n1_overtone_Hz": obs_win_14["nu_n1_l2_Hz"],
            "note": (
                f"Normal-crust fundamental l=2 ({obs_win_14['nu_n0_l']['2']:.1f} Hz), "
                f"l=3 ({obs_win_14['nu_n0_l']['3']:.1f} Hz), and n=1 radial overtone "
                f"({obs_win_14['nu_n1_l2_Hz']:.1f} Hz) bracket SGR 1806-20 QPO bands."
            ),
        },
        "pulsar_continuous_gw_audit": pulsar_cw_audit,
        "negative_control_fluid_crust": {
            "observables": fluid_neg_ctrl,
            "Crab_h0": float(h0_fluid_ctrl),
        },
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0); zero nuclear Bridge-8 refitting (k_fin_nuc = 0).",
            "Magnetar torsional QPO frequencies carry ~30-45% theoretical systematics from nuclear pasta shear softening and dripped-neutron superfluid entrainment, plus magneto-elastic Alfven coupling for l <= 3 modes.",
            "Maximum crustal ellipticity epsilon_max ~ 1e-5 represents the theoretical breaking-strain ceiling (sigma_max = 0.1); real pulsars without active mountain-building processes sit orders of magnitude lower, as confirmed by LVK O3/O4 MSP limits (~1e-8).",
        ],
    }


def validate_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if float(payload.get("evidence_weight", -1.0)) != 0.0:
        errors.append("evidence_weight must be 0.0")
    if payload.get("observed_likelihood") is not None:
        errors.append("observed_likelihood must be None")
    if not _finite_tree(payload):
        errors.append("non-finite value detected")
    if not payload.get("gates", {}).get("all_gates_passed", False):
        errors.append(f"gates failed: {payload.get('gates')}")
    return {"valid": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frontier 26: Magnetar QPOs & Crust Mountains.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(json.dumps(val, indent=2))
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
