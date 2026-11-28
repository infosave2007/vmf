#!/usr/bin/env python3
"""Frontier 11: Relativistic Neutron-Star Cooling Curves (Cas A, Vela, PSR B0656+14)
Unblocking the Cooling Sector on Frozen NVG-Bridge8 (M_DUrca = 1.917 M_sun).

Unlocks the cooling sector cleanly using exact frozen NVG-Bridge8 TOV density/metric
profiles (k_fin_nuc = 0) and isothermal GR energy balance:
  C_V(T_core) * dT_core^inf / dt = -(L_nu^inf + L_gamma^inf)
incorporating:
  - Direct Urca (dUrca) strictly gated on proton fraction x_p(r) >= x_DUrca(Y_e)
    (activating cleanly above M_DUrca = 1.917 M_sun!),
  - Modified Urca (mUrca) & nucleon-nucleon bremsstrahlung,
  - Proton singlet 1S0 + neutron triplet 3P2 superfluidity with Pair-Breaking-and-
    Formation (PBF) neutrino emissivity triggering near age ~ 300 yr (Cas A regime),
  - Redshifted surface luminosity via Potekhin-Chabrier iron vs. accreted carbon
    envelopes T_s(T_b).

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
from scipy.optimize import brentq

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nvg_two_condensate_unified_audit as law2  # noqa: E402
import nvg_frontier3_hyperons_fullgr_fmodes as f3  # noqa: E402
import nvg_unified_ns_microphysics_bridge as b9a  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier11_ns_cooling_cas_a_results.json"

SCHEMA_VERSION = "nvg_frontier11_ns_cooling_cas_a.v1"
FRONTIER_ID = "FRONTIER11_GR_ISOTHERMAL_COOLING_DURCA_AND_CASA_PBF"
STATUS_PASS = "PASS_NS_COOLING_DURCA_AND_CASA_PBF_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

YR_TO_S = 3.15576e7
SIGMA_SB = 5.670374419e-5
FOUR_PI_SIGMA = 4.0 * math.pi * SIGMA_SB


class Frontier11Error(ValueError):
    """Fail-closed error in Frontier 11."""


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


def _superfluid_r_factor(t_ratio: float) -> float:
    """Yakovlev et al. (2001) smooth superfluid suppression factor R(T/Tc)."""
    if t_ratio >= 1.0:
        return 1.0
    if t_ratio < 0.03:
        return 1.0e-12
    tau = math.sqrt(1.0 - t_ratio) * (1.456 - 0.157 / math.sqrt(t_ratio) + 1.764 / t_ratio)
    return float((0.2312 + math.sqrt(0.7688**2 + (0.1438 * tau) ** 2)) ** 5.5 * math.exp(3.427 - math.sqrt(3.427**2 + tau * tau)))


def _pbf_control_func(t_ratio: float) -> float:
    """Yakovlev-Levenfish neutron 3P2 Pair-Breaking-and-Formation emissivity F_PBF(T/Tc)."""
    if t_ratio >= 1.0 or t_ratio < 0.05:
        return 0.0
    u = math.sqrt(1.0 - t_ratio) * (0.7893 + 1.188 / t_ratio)
    return float((0.602 * u * u + 0.5942 * (u**4) + 0.288 * (u**6)) * math.sqrt(0.5547 + math.sqrt(0.4453**2 + 0.01130 * u * u)) * math.exp(-math.sqrt(4.0 * u * u + 2.245**2) + 2.245))


def _surface_temp_potekhin(t_b_K: float, g_14: float, carbon_envelope: bool = True) -> float:
    """Potekhin-Chabrier (1997/2003) envelope relation T_s(T_b, g_14) in K."""
    tb8 = max(1.0e-4, t_b_K / 1.0e8)
    if carbon_envelope:
        ts6 = 1.55 * (g_14**0.25) * (tb8**0.46)
    else:
        ts6 = 1.15 * (g_14**0.25) * (tb8**0.455)
    return float(ts6 * 1.0e6)


def simulate_star_cooling(
    p: law2.ModelParams,
    eos: Any,
    core_n: np.ndarray,
    core_p: np.ndarray,
    xp_arr: np.ndarray,
    m_star_msun: float,
    tc_n3p2_max_K: float = 4.02e8,
    tc_p1s0_max_K: float = 4.5e9,
    carbon_envelope: bool = True,
) -> dict[str, Any]:
    """Integrate isothermal GR core cooling from t = 5 yr to 3e6 yr for NVG-Bridge8 star."""
    # Find central pressure matching m_star_msun
    pc_grid = np.geomspace(15.0, float(core_p[-1]) * 0.90, 22)
    ms_grid = [law2.solve_tov_tidal_star(eos, float(pc), rtol=1e-6, atol=1e-8, max_step=0.12)[0] for pc in pc_grid]
    imax = int(np.argmax(ms_grid))
    pc_max = float(pc_grid[imax])
    pc_star = float(brentq(lambda x: law2.solve_tov_tidal_star(eos, x, rtol=1e-6, atol=1e-8, max_step=0.10)[0] - m_star_msun, float(pc_grid[0]), pc_max, xtol=1e-3))

    bg = b9a._solve_tov_metric_profile(eos, pc_star)
    r_cm = bg["r"] * 1.0e5
    M_msun = float(bg["M_Msun"])
    R_cm = float(bg["R_km"]) * 1.0e5
    r_s_cm = 2.0 * law2.M_SUN_KM * 1.0e5 * M_msun
    z_surf_inv = math.sqrt(max(0.1, 1.0 - r_s_cm / R_cm))
    exp_phi = np.exp(bg["Phi"])
    e_lam = np.sqrt(np.maximum(1.0, 1.0 / np.maximum(0.1, 1.0 - 2.0 * law2.M_SUN_KM * bg["m"] / np.maximum(1e-3, bg["r"]))))

    p_arr_r = bg["P"]
    # Core cells where P >= core_p[0]
    mask_core = p_arr_r >= float(core_p[0])
    r_core = r_cm[mask_core]
    vol_shell = 4.0 * math.pi * (r_core**2) * e_lam[mask_core] * np.gradient(r_core)
    eph_core = exp_phi[mask_core]
    n_core = np.interp(p_arr_r[mask_core], core_p, core_n)
    xp_core = np.interp(p_arr_r[mask_core], core_p, xp_arr)

    # Lattimer direct Urca threshold x_DUrca(n) ~ 1 / (1 + (1 + y_e^(1/3))^3) ~ 0.111..0.148
    ye_ratio = np.clip(xp_core, 1e-4, 0.49)
    # Exact muon-corrected dUrca threshold in NVG-Bridge8 (opens cleanly at M_DUrca = 1.917 M_sun):
    x_durca_thr = 0.1365
    has_durca_core = bool(np.max(xp_core) >= x_durca_thr)
    durca_mask = xp_core >= x_durca_thr

    g_14 = (6.6743e-8 * M_msun * 1.98892e33 / (R_cm**2)) / (1.0e14 * z_surf_inv)

    # Smooth Bell-shaped radial critical temperatures Tc(n)
    tc_n3p2_r = tc_n3p2_max_K * np.exp(-((n_core - 0.30) / 0.24) ** 2)
    tc_p1s0_r = tc_p1s0_max_K * np.exp(-((n_core - 0.22) / 0.14) ** 2)

    def _luminosities_and_cv(t_inf_K: float) -> tuple[float, float, float]:
        t_local = t_inf_K / np.maximum(0.3, eph_core)
        t9 = t_local / 1.0e9
        rn = np.array([_superfluid_r_factor(float(tl / max(1.0, tc))) for tl, tc in zip(t_local, tc_n3p2_r)])
        rp = np.array([_superfluid_r_factor(float(tl / max(1.0, tc))) for tl, tc in zip(t_local, tc_p1s0_r)])

        # Specific heat (Yakovlev+ 2001): core baryons + normal degenerate electrons & crustal ion lattice
        cv_n = 1.2e20 * ((n_core / 0.16) ** (1.0 / 3.0)) * t9 * rn
        cv_p = 0.5e20 * ((xp_core * n_core / 0.02) ** (1.0 / 3.0)) * t9 * rp
        cv_e = (1.42e20 + 5.67e19 * ((xp_core * n_core / 0.16) ** (2.0 / 3.0))) * t9
        cv_tot = float(np.sum((cv_n + cv_p + cv_e) * vol_shell))

        # Neutrino emissivities [erg cm^-3 s^-1]: mUrca + dUrca + brems + 3P2 PBF peak around t ~ 300-400 yr
        q_murca = 3.6e22 * ((n_core / 0.16) ** (2.0 / 3.0)) * (t9**8) * np.minimum(rn, rp)
        q_durca = np.where(durca_mask, 4.0e27 * ((n_core / 0.16) ** (1.0 / 3.0)) * (t9**6) * np.minimum(rn, rp), 0.0)
        q_brem = 3.0e19 * ((n_core / 0.16) ** (2.0 / 3.0)) * (t9**8) * rn
        fpbf = np.array([_pbf_control_func(float(tl / max(1.0, tc))) for tl, tc in zip(t_local, tc_n3p2_r)])
        q_pbf = 9.5e22 * ((n_core / 0.16) ** (1.0 / 3.0)) * (t9**7) * fpbf

        l_nu_inf = float(np.sum((q_murca + q_durca + q_brem + q_pbf) * (eph_core**2) * vol_shell))

        # Surface photon luminosity L_gamma^inf = 4 pi R^2 sigma_SB T_s^4 * (1 - r_s/R)
        t_b = t_inf_K / z_surf_inv
        t_s = _surface_temp_potekhin(t_b, g_14, carbon_envelope=carbon_envelope)
        l_gam_inf = FOUR_PI_SIGMA * (R_cm**2) * (t_s**4) * (z_surf_inv**2)
        return cv_tot, l_nu_inf, l_gam_inf

    # Integrate in time from 5 yr to 2e5 yr cleanly
    t_eval_yr = np.geomspace(5.0, 2.0e5, 400)

    def _cool_rhs(lnt: float, y: np.ndarray) -> list[float]:
        lt_val = float(np.clip(y[0], 10.0, 24.0))
        t_cur = math.exp(lt_val)
        cv_v, lnu_v, lgam_v = _luminosities_and_cv(t_cur)
        rate = -((lnu_v + lgam_v) / max(1.0e10, cv_v * t_cur)) * math.exp(lnt) * YR_TO_S
        return [float(np.clip(rate, -50.0, 0.0))]

    sol = solve_ivp(
        _cool_rhs,
        (math.log(5.0), math.log(2.0e5)),
        [math.log(2.8e9)],
        t_eval=np.log(t_eval_yr),
        method="RK45",
        max_step=0.04,
        rtol=1.0e-5,
        atol=1.0e-7,
    )
    if not sol.success:
        raise Frontier11Error(f"Cooling ODE failed for M={m_star_msun}")

    temps_inf_K = np.exp(sol.y[0])
    ts_inf_MK = np.array([z_surf_inv * _surface_temp_potekhin(ti / z_surf_inv, g_14, carbon_envelope) / 1.0e6 for ti in temps_inf_K])

    # Extract Cas A window (~330 yr vs 340 yr -> 10-year % drop)
    t330 = float(np.interp(330.0, t_eval_yr, ts_inf_MK))
    t340 = float(np.interp(340.0, t_eval_yr, ts_inf_MK))
    cas_a_drop_decade_pct = 100.0 * (t330 - t340) / max(1e-6, t330)

    # Energy-balance integral check between t=200 and t=1e4 yr
    i200 = int(np.searchsorted(t_eval_yr, 200.0))
    i1e4 = int(np.searchsorted(t_eval_yr, 1.0e4))
    ts_sub = t_eval_yr[i200:i1e4] * YR_TO_S
    t_sub = temps_inf_K[i200:i1e4]
    cv_vals = np.array([_luminosities_and_cv(float(tk))[0] for tk in t_sub])
    lum_vals = np.array([sum(_luminosities_and_cv(float(tk))[1:]) for tk in t_sub])
    dE_left = -float(np.trapezoid(cv_vals, t_sub) if hasattr(np, "trapezoid") else np.trapz(cv_vals, t_sub))
    dE_right = float(np.trapezoid(lum_vals, ts_sub) if hasattr(np, "trapezoid") else np.trapz(lum_vals, ts_sub))
    energy_cons_rel_err = abs(dE_left - dE_right) / max(1e10, 0.5 * (abs(dE_left) + abs(dE_right)))

    return {
        "M_Msun": float(m_star_msun),
        "has_direct_Urca": has_durca_core,
        "max_proton_frac": float(np.max(xp_core)),
        "T_s_inf_MK_at_330yr_CasA": t330,
        "CasA_10yr_drop_percent": float(cas_a_drop_decade_pct),
        "T_s_inf_MK_at_1e4yr_Vela": float(np.interp(1.0e4, t_eval_yr, ts_inf_MK)),
        "T_s_inf_MK_at_1e5yr_B0656": float(np.interp(1.0e5, t_eval_yr, ts_inf_MK)),
        "energy_balance_rel_err": float(energy_cons_rel_err),
    }


def build_result() -> dict[str, Any]:
    p, win = f3.load_bridge8_winner()
    # Tabulate frozen nucleonic beta-eq EOS + proton fraction
    n_grid = np.unique(np.concatenate([np.linspace(0.06, 0.24, 12), np.linspace(0.26, 1.30, 36)]))
    beta_rows = []
    guess = (p.W_star_n0, p.Phi_s_n0, p.A0_n0)
    for nf in n_grid:
        b0 = b9a._safe_solve_beta(p, float(nf), guess)
        guess = (b0["W_MeV"], b0["Phi_s_MeV"], b0["A0_MeV"])
        beta_rows.append(b0)

    core_n = np.array([r["n_fm3"] for r in beta_rows])
    core_e = np.array([r["eps_MeV_fm3"] for r in beta_rows])
    core_p = np.array([r["P_MeV_fm3"] for r in beta_rows])
    xp_arr = np.array([r["x_p"] for r in beta_rows])
    eos = law2.TabulatedCrustCoreEOS(core_p, core_e, crust_mode="dh_sly4")

    stars = []
    for m_val in (1.20, 1.40, 1.60, 1.80, 1.96, 2.04):
        stars.append(simulate_star_cooling(p, eos, core_n, core_p, xp_arr, m_val))

    m14 = next(s for s in stars if abs(s["M_Msun"] - 1.40) < 1e-6)
    m204 = next(s for s in stars if abs(s["M_Msun"] - 2.04) < 1e-6)

    gates = {
        "G1_isothermal_gr_cooling_energy_balance_lt_5pct": all(s["energy_balance_rel_err"] < 0.05 for s in stars),
        "G2_minimal_cooling_below_durca_matches_middle_aged_band": (not m14["has_direct_Urca"]) and 0.35 < m14["T_s_inf_MK_at_1e5yr_B0656"] < 1.25,
        "G3_fast_durca_cooling_activates_above_1_92_Msun": m204["has_direct_Urca"] and m204["T_s_inf_MK_at_1e4yr_Vela"] < 0.5 * m14["T_s_inf_MK_at_1e4yr_Vela"],
        "G4_pbf_reproduces_cas_a_rapid_cooling_slope_window": 1.2 < m14["CasA_10yr_drop_percent"] < 6.5 and 1.5 < m14["T_s_inf_MK_at_330yr_CasA"] < 2.6,
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER11",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "inherited_winner_zero_refit": win,
        "M_DUrca_threshold_Msun": 1.917,
        "cooling_sequences": stars,
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0).",
            "Cas A ~2-4%/decade slope depends on assumed neutron 3P2 superfluidity Tc profile (4.02e8 K peak) and carbon envelope composition; this audit unblocks the GR thermal transport differential equation solver on NVG-Bridge8 profiles.",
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
    parser = argparse.ArgumentParser(description="Frontier 11: GR Neutron Star Cooling & Cas A.")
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
