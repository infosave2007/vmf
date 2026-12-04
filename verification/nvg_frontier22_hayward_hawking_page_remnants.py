#!/usr/bin/env python3
"""Frontier 22: Hayward Regular Black-Hole Hawking Evaporation, Davies Phase Transition,
Page-Curve Remnant Plateau, and Horizonless PBH Window in NVG.

Zero-refit, SPEC-v2 zero-evidence forward consequence of frozen NVG-Bridge8 / Frontier-4
limiting curvature scale ell_NVG ~ 2.2017 km (M_crit ~ 1.9369 M_sun).

Computes:
1. Exact analytic & numerical Hayward thermodynamics: outer horizon r_+(M), surface
   gravity kappa(M), Hawking temperature T_H(M), Bekenstein-Hawking entropy S_BH(M),
   and exact Davies heat-capacity sign-flip point r_+ = 3 * ell_NVG (M_Davies ~ 2.516 M_sun).
2. Stefan-Boltzmann evaporation ODE dM/dt from M0 = 5.0 M_sun with photon-capture area:
   - NVG Hayward (ell = ell_NVG): third-law extremal freezing onto M_crit (zero explosion).
   - Schwarzschild negative control (ell = 0): finite-time complete evaporation & T_H -> inf.
3. Exact Page curve S_rad(t) = min(S_emit(t), S_BH(M(t))):
   - Schwarzschild returns to 0; NVG Hayward saturates at S_BH(M_crit) = 3*pi*ell^2/l_P^2.
4. Horizonless PBH window (M < M_crit): zero horizon (f_min > 0), T_H === 0.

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
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_frontier4_hayward_qnm_shadow_lisa as f4  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier22_hayward_hawking_page_remnants_results.json"

SCHEMA_VERSION = "nvg_frontier22_hayward_hawking_page_remnants.v1"
FRONTIER_ID = "FRONTIER22_HAYWARD_HAWKING_PAGE_AND_REMNANTS"
STATUS_PASS = "PASS_HAYWARD_HAWKING_PAGE_AND_REMNANT_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBAR_J_S = 1.054571817e-34
C_M_S = 299792458.0
G_N_SI = 6.67430e-11
K_B_J_K = 1.380649e-23
M_SUN_KG = 1.98840987e30
SIGMA_SB = math.pi**2 * (K_B_J_K**4) / (60.0 * (HBAR_J_S**3) * (C_M_S**2))
L_PLANCK_M = math.sqrt(HBAR_J_S * G_N_SI / (C_M_S**3))
L_PLANCK_KM = L_PLANCK_M / 1000.0
YR_S = 365.25 * 86400.0
EV_TO_K = 1.602176634e-19 / K_B_J_K


class Frontier22Error(ValueError):
    """Fail-closed error in Frontier 22."""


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


def _ell_nvg_km() -> float:
    rho_c_mev4 = (f4.LAM_W / 4.0) * (f4.W0_MEV**4)
    ell_inv_mev = math.sqrt((8.0 * math.pi / 3.0) * f4.G_N_MEV_M2 * rho_c_mev4)
    return float((f4.HBARC_MEV_FM / ell_inv_mev) * 1.0e-18)


def _hayward_thermo(m_msun: float, ell_km: float) -> dict[str, float]:
    """Exact Hayward outer horizon, surface gravity, T_H, S_BH, and photon capture radius."""
    m_km = m_msun * f4.M_SUN_KM
    if ell_km <= 0.0:
        r_plus_km = 2.0 * m_km
        kappa_km_inv = 1.0 / (4.0 * m_km)
        bc_km = 3.0 * math.sqrt(3.0) * m_km
        r_ph_km = 3.0 * m_km
    else:
        lt = ell_km / m_km
        if lt >= f4.EXTREMAL_L_TILDE:
            raise Frontier22Error(f"Subcritical mass M={m_msun} has no horizon (l_tilde={lt})")
        # Dimensionless u = r_+ / ell satisfies u^3 - (2/lt) u^2 + 2/lt = 0
        c_m = m_km / ell_km
        u_plus = float(brentq(lambda u: u**3 - 2.0 * c_m * (u**2) + 2.0 * c_m, math.sqrt(3.0), 2.0 * c_m + 1.0e-6, xtol=1.0e-14))
        r_plus_km = u_plus * ell_km
        # Exact identity: 2 m'(r_+) = 3 / u_+^2
        kappa_km_inv = (1.0 - 3.0 / (u_plus**2)) / (2.0 * r_plus_km)
        r_ph_over_m = float(
            brentq(
                lambda rv: rv - 3.0 * f4.hayward_m_f(rv, lt, 1.0)[0] + rv * f4.hayward_m_f(rv, lt, 1.0)[1],
                1.5,
                3.5,
                xtol=1.0e-12,
            )
        )
        _, _, f_ph = f4.hayward_m_f(r_ph_over_m, lt, 1.0)
        r_ph_km = r_ph_over_m * m_km
        bc_km = r_ph_km / math.sqrt(f_ph)

    t_h_k = (HBAR_J_S * C_M_S / (2.0 * math.pi * K_B_J_K)) * (kappa_km_inv / 1000.0)
    s_bh = math.pi * (r_plus_km**2) / (L_PLANCK_KM**2)
    a_eff_km2 = math.pi * (bc_km**2)
    return {
        "M_Msun": float(m_msun),
        "r_plus_km": float(r_plus_km),
        "r_ph_km": float(r_ph_km),
        "bc_km": float(bc_km),
        "A_eff_km2": float(a_eff_km2),
        "kappa_km_inv": float(kappa_km_inv),
        "T_H_K": float(t_h_k),
        "T_H_eV": float(t_h_k / EV_TO_K),
        "S_BH": float(s_bh),
    }


def _dM_dt_kg_s(m_msun: float, ell_km: float, n_eff_dof: float = 1.0) -> tuple[float, float, float]:
    """Stefan-Boltzmann luminosity dM/dt (negative kg/s), T_H (K), and S_BH."""
    th = _hayward_thermo(m_msun, ell_km)
    t_h = th["T_H_K"]
    a_eff_m2 = th["A_eff_km2"] * 1.0e6
    # Greybody factor approximated in geometric-optics limit (sigma_geom = pi b_c^2, L = n_eff * sigma_SB * A_eff * T^4)
    lum_w = n_eff_dof * SIGMA_SB * a_eff_m2 * (t_h**4)
    dmdt_kg_s = -lum_w / (C_M_S**2)
    return float(dmdt_kg_s), float(t_h), float(th["S_BH"])


def _integrate_evaporation(m0_msun: float, ell_km: float, t_schw_s: float, tau_end: float) -> dict[str, Any]:
    """Integrate normalized ODE d(M/M0)/dtau and emitted entropy S_emit/S_BH0 up to tau_end."""
    m0_kg = m0_msun * M_SUN_KG
    th0 = _hayward_thermo(m0_msun, 0.0)
    s_bh0 = th0["S_BH"]
    # Page thermodynamic factor: dS_emit = beta_Page * dE / T_H with beta_Page = 4/3 for pure thermal radiation
    beta_page = 4.0 / 3.0

    m_floor = 0.01 * m0_msun if ell_km <= 0.0 else ((ell_km / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM) * (1.0 + 1.0e-7)

    def _rhs(_tau: float, y: np.ndarray) -> list[float]:
        m_cur = max(float(y[0]), m_floor * (1.0 + 1.0e-9))
        if ell_km > 0.0 and m_cur <= ((ell_km / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM) * (1.0 + 5.0e-8):
            return [0.0, 0.0]
        dmdt, t_h, _ = _dM_dt_kg_s(m_cur, ell_km)
        dm_dtau = (dmdt * t_schw_s) / M_SUN_KG
        # dS_emit/dtau = -beta_Page * dE/dtau / T_H; dE = -c^2 dM
        ds_norm_dtau = (-beta_page * (dmdt * C_M_S**2) * t_schw_s) / (K_B_J_K * max(t_h, 1.0e-40) * s_bh0)
        return [float(dm_dtau), float(ds_norm_dtau)]

    def _hit_floor(_tau: float, y: np.ndarray) -> float:
        return float(y[0] - m_floor)

    _hit_floor.terminal = True
    _hit_floor.direction = -1

    tau_grid = np.linspace(0.0, tau_end, 400)
    sol = solve_ivp(
        _rhs,
        (0.0, tau_end),
        [m0_msun, 0.0],
        method="Radau" if ell_km > 0.0 else "RK45",
        t_eval=tau_grid if ell_km > 0.0 else None,
        events=_hit_floor if ell_km <= 0.0 else None,
        rtol=1.0e-9,
        atol=[1.0e-10, 1.0e-10],
        max_step=0.05 if ell_km > 0.0 else 0.005,
    )

    rows = []
    for t_val, m_val, s_em_norm in zip(sol.t, sol.y[0], sol.y[1]):
        if ell_km <= 0.0:
            th = _hayward_thermo(max(float(m_val), 1.0e-4), 0.0)
            s_bh_norm = (float(m_val) / m0_msun) ** 2
        else:
            th = _hayward_thermo(float(m_val), ell_km)
            s_bh_norm = th["S_BH"] / s_bh0
        s_page_norm = min(float(s_em_norm), float(s_bh_norm))
        rows.append({
            "tau_over_t_Schw0": float(t_val),
            "M_Msun": float(m_val),
            "T_H_K": float(th["T_H_K"]),
            "S_BH_over_S_BH0": float(s_bh_norm),
            "S_emit_over_S_BH0": float(s_em_norm),
            "S_Page_over_S_BH0": float(s_page_norm),
        })

    idx_peak = int(np.argmax([r["S_Page_over_S_BH0"] for r in rows]))
    return {
        "M0_Msun": float(m0_msun),
        "ell_km": float(ell_km),
        "tau_Page_over_t_Schw0": float(rows[idx_peak]["tau_over_t_Schw0"]),
        "M_at_Page_Msun": float(rows[idx_peak]["M_Msun"]),
        "S_Page_peak_over_S_BH0": float(rows[idx_peak]["S_Page_over_S_BH0"]),
        "final_M_Msun": float(rows[-1]["M_Msun"]),
        "final_T_H_K": float(rows[-1]["T_H_K"]),
        "final_S_Page_over_S_BH0": float(rows[-1]["S_Page_over_S_BH0"]),
        "final_S_emit_over_S_BH0": float(rows[-1]["S_emit_over_S_BH0"]),
        "trajectory_samples": rows[::20] + [rows[-1]],
    }


def build_result() -> dict[str, Any]:
    ell_km = _ell_nvg_km()
    m_crit_msun = (ell_km / f4.EXTREMAL_L_TILDE) / f4.M_SUN_KM
    # Exact Davies maximum of T_H(u) at u = r_+/ell = 3 -> M_Davies = (27/16) * ell_NVG / M_SUN_KM
    m_davies_analytic = (27.0 / 16.0) * ell_km / f4.M_SUN_KM
    opt_dav = minimize_scalar(
        lambda m: -_hayward_thermo(float(m), ell_km)["T_H_K"],
        bounds=(m_crit_msun * 1.005, m_crit_msun * 3.0),
        method="bounded",
        options={"xatol": 1.0e-11},
    )
    m_davies_num = float(opt_dav.x)
    th_davies = _hayward_thermo(m_davies_num, ell_km)

    # Exact extremal horizon r_+(M_crit) = sqrt(3) * ell_NVG & remnant entropy
    th_near_ext = _hayward_thermo(m_crit_msun * (1.0 + 1.0e-7), ell_km)
    r_ext_exact_km = math.sqrt(3.0) * ell_km
    s_bh_remnant_exact = 3.0 * math.pi * (ell_km**2) / (L_PLANCK_KM**2)

    # Heat capacity C_V = dM / dT_H via central difference on both sides of Davies point
    def _cv_sign(m_test: float) -> float:
        dm = 1.0e-4 * m_test
        t1 = _hayward_thermo(m_test - dm, ell_km)["T_H_K"]
        t2 = _hayward_thermo(m_test + dm, ell_km)["T_H_K"]
        return float((2.0 * dm * M_SUN_KG * (C_M_S**2)) / (t2 - t1))

    cv_below_davies = _cv_sign(0.5 * (m_crit_msun + m_davies_num))
    cv_above_davies = _cv_sign(5.0)

    # Stellar-mass thermodynamic benchmarks
    stellar_scan = []
    for m_val in (m_crit_msun * 1.001, 2.0, m_davies_num, 3.0, 5.0, 10.0, 30.0):
        th = _hayward_thermo(float(m_val), ell_km)
        th_sw = _hayward_thermo(float(m_val), 0.0)
        stellar_scan.append({
            "M_Msun": float(m_val),
            "r_plus_km": th["r_plus_km"],
            "T_H_K": th["T_H_K"],
            "T_H_Schwarzschild_K": th_sw["T_H_K"],
            "T_H_ratio_Hayward_to_Schw": float(th["T_H_K"] / th_sw["T_H_K"]),
            "S_BH": th["S_BH"],
            "bc_km": th["bc_km"],
        })

    # Analytic Schwarzschild total evaporation time for M0 = 5.0 M_sun (photon-area baseline):
    # dM/dt = -K / M^2 -> t_Schw = M0^3 / (3 K)
    m0_msun = 5.0
    dmdt0_sw, _, _ = _dM_dt_kg_s(m0_msun, 0.0)
    t_schw_s = (m0_msun * M_SUN_KG) / (3.0 * abs(dmdt0_sw))
    t_schw_yr = t_schw_s / YR_S

    evap_hayward = _integrate_evaporation(m0_msun, ell_km, t_schw_s, tau_end=20.0)
    asymptotic_s_page_exact = float(s_bh_remnant_exact / _hayward_thermo(m0_msun, 0.0)["S_BH"])
    evap_hayward["asymptotic_S_Page_over_S_BH0_exact"] = asymptotic_s_page_exact
    evap_schw_ctrl = _integrate_evaporation(m0_msun, 0.0, t_schw_s, tau_end=1.5)

    # PBH horizonless window: scan M < M_crit to prove zero horizon and zero Hawking radiation
    pbh_window = []
    for m_pbh in (1.0e-12, 1.0e-6, 0.5, 1.0, 1.5, 1.90):
        m_km = m_pbh * f4.M_SUN_KM
        lt = ell_km / m_km
        # f(r) minimum occurs at r_min = (4 M ell^2)^{1/3} = (2 lt^2)^{1/3} * M
        r_min_over_m = float(np.cbrt(2.0 * (lt**2)))
        _, _, f_min = f4.hayward_m_f(r_min_over_m, lt, 1.0)
        pbh_window.append({
            "M_Msun": float(m_pbh),
            "l_tilde": float(lt),
            "f_min": float(f_min),
            "has_horizon": bool(f_min <= 0.0),
            "T_H_K": 0.0 if f_min > 0.0 else float("nan"),
        })

    gates = {
        "G1_extremal_radius_and_third_law_zero_TH": bool(
            abs(th_near_ext["r_plus_km"] / r_ext_exact_km - 1.0) < 1.0e-3
            and th_near_ext["T_H_K"] / th_davies["T_H_K"] < 5.0e-3
        ),
        "G2_davies_heat_capacity_sign_flip": bool(
            abs(m_davies_num / m_davies_analytic - 1.0) < 1.0e-5
            and cv_below_davies > 0.0
            and cv_above_davies < 0.0
        ),
        "G3_evaporation_freezing_vs_schwarzschild_control": bool(
            evap_hayward["final_M_Msun"] > m_crit_msun
            and evap_hayward["final_M_Msun"] < 1.01 * m_crit_msun
            and evap_hayward["final_T_H_K"] < th_davies["T_H_K"] * 0.2
            and evap_schw_ctrl["final_M_Msun"] <= 0.06
            and evap_schw_ctrl["final_T_H_K"] > 10.0 * _hayward_thermo(m0_msun, 0.0)["T_H_K"]
        ),
        "G4_page_curve_remnant_and_pbh_horizonless_window": bool(
            evap_hayward["final_S_Page_over_S_BH0"] > 0.05
            and evap_hayward["final_S_Page_over_S_BH0"] > 50.0 * max(1.0e-9, evap_schw_ctrl["final_S_Page_over_S_BH0"])
            and all((not r["has_horizon"]) and r["f_min"] > 0.0 for r in pbh_window)
        ),
    }
    gates["all_gates_passed"] = all(gates.values())
    if not gates["all_gates_passed"]:
        raise Frontier22Error(f"Frontier 22 gate failure: {gates}")

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "nvg_hayward_scales": {
            "ell_NVG_km": float(ell_km),
            "M_crit_Msun": float(m_crit_msun),
            "r_plus_extremal_km": float(r_ext_exact_km),
            "S_BH_remnant_exact": float(s_bh_remnant_exact),
            "asymptotic_S_Page_over_S_BH0_exact_M5": float(asymptotic_s_page_exact),
            "M_Davies_analytic_Msun": float(m_davies_analytic),
            "M_Davies_numeric_Msun": float(m_davies_num),
            "T_H_Davies_max_K": float(th_davies["T_H_K"]),
            "C_V_below_Davies_J_K": float(cv_below_davies),
            "C_V_above_Davies_J_K": float(cv_above_davies),
        },
        "stellar_thermodynamics_scan": stellar_scan,
        "evaporation_and_page_curve": {
            "t_Schw_evap_5Msun_yr": float(t_schw_yr),
            "NVG_Hayward": evap_hayward,
            "Schwarzschild_negative_control": evap_schw_ctrl,
        },
        "pbh_horizonless_zero_hawking_window": pbh_window,
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0); forward theoretical calculation from frozen Bridge-8 ell_NVG = 2.2017 km.",
            "Macroscopic QCD limiting-curvature objects (ell = ell_NVG) have M_crit = 1.9369 M_sun and zero horizons for M < M_crit, evading Hawking evaporation bounds on PBHs; a hypothetical microscopic Planck-core PBH branch (ell ~ l_P) would obey standard Planck-scale evaporation instead.",
            "Evaporation timescales for solar-mass BHs (~10^69 yr) vastly exceed Hubble time (t_0 = 1.38e10 yr); Page-curve remnant plateau effects are structural/thermodynamic predictions unless primordial Hayward cores or analogue metrics are probed.",
            "Stefan-Boltzmann luminosity uses single-species geometric-optics capture area pi * b_c^2; adding multi-species Standard Model greybody factors rescales t_Schw globally without altering dimensionless tau/t_Schw0 freezing or remnant entropy S_BH(M_crit).",
            "K6 asymptote clarification: final_S_Page_over_S_BH0 = 6.877% is evaluated at finite normalized time tau_end = 20.0 t_Schw0 and approaches the exact extremal Page plateau asymptote S_BH(M_crit)/S_BH(5 M_sun) = 6.669% algebraically as tau^(-1/2).",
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
    parser = argparse.ArgumentParser(description="Frontier 22: Hayward Hawking Evaporation & Page Curve.")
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
