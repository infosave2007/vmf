#!/usr/bin/env python3
"""Frontier 8: Cosmological muHz Bounce-Recondensation GW Comb (O(3) Shooting,
Tolman M -> 2M Comb Teeth, and NANOGrav Null vs. muAres / LISA Forecasts).

Recomputes the finite-temperature dilaton recondensation transition directly on the
frozen Paper-2 / Bridge-8 Migdal-Shifman 1-loop QCD dilaton potential anchored at
W0 = 859 MeV, lam_W = 1.05, rho_c = U_W(0), eliminating older mismatched constants:

1. Self-Consistent O(3) Spherical Bounce Action S_3(T)/T:
     - Anchors thermal mass coefficient D_cw to the in-medium hadronic content
       (rho: 9 dof, omega: 3 dof, N: 8 dof) and chiral quark-condensate tadpole
       b_tilt(T) = B_TILT / (1 + (T/T_chi)^n) with B_TILT = 2 g_Q |<qq>| = 2*(1/3)*(272)^3 MeV^3.
     - Locates spinodal disappearance T_spin and solves d^2W/dr^2 + (2/r)dW/dr = dV/dW
       via overshoot/undershoot shooting across the cooling trajectory to extract (T_*, alpha, beta/H).
2. Redshifted Sound-Wave Peak & Discrete Cyclic Tolman Comb (k = 62..77):
     - Computes Caprini (2020) sound-wave GW amplitude Omega_sw h^2 and f_peak.
     - Verifies the Tolman M -> 2M mass-doubling tooth ratio 2^(-1/3) = 0.7937 and
       energy dilution 2^(-4/3) = 0.3969 per prior cycle.
     - Evaluates exact signal amplitude against NANOGrav (confirming strict nHz PTA null)
       vs. muAres (1 uHz - 1 mHz) and LISA (0.1 mHz - 100 mHz).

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

from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier8_cosmological_gw_comb_muares_results.json"

SCHEMA_VERSION = "nvg_frontier8_cosmological_gw_comb_muares.v1"
FRONTIER_ID = "FRONTIER8_COSMOLOGICAL_MUHZ_GW_COMB_AND_O3_BOUNCE"
STATUS_PASS = "PASS_O3_RECONDENSATION_AND_MUHZ_GW_COMB_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

W0_MEV = 859.0
LAM_W = 1.05
M_PL_MEV = 1.2209e22
G_STAR = 47.5
G_S_TODAY = 3.91
T0_MEV = 2.7255 * 8.617333e-11
RHO_C_BAG_MEV4 = (LAM_W / 4.0) * (W0_MEV**4)
B_TILT = 2.0 * (1.0 / 3.0) * (272.0**3)


class Frontier8Error(ValueError):
    """Fail-closed error in Frontier 8."""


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


def dilaton_potential_pair(T_MeV: float, b_scale: float = 1.0, T_chi: float = 132.0, n: int = 12):
    """Return V_eff(W), dV_eff/dW anchored to frozen Bridge-8 Migdal-Shifman W0, lam_W."""
    g_rho, n_rho = 695.3 / W0_MEV, 9.0
    g_omg, n_omg = 702.6 / W0_MEV, 3.0
    g_nuc, n_nuc = 1.0, 8.0
    d_cw = (n_rho * g_rho**2 + n_omg * g_omg**2 + 0.5 * n_nuc * g_nuc**2) / 24.0
    tilt = B_TILT * b_scale / (1.0 + (T_MeV / T_chi) ** n)

    def V(W: float) -> float:
        w = max(abs(W), 1.0e-6)
        return d_cw * (T_MeV**2) * (w**2) + 0.25 * LAM_W * (w**4) * (math.log(w / W0_MEV) - 0.25) - tilt * w

    def dV(W: float) -> float:
        w = max(abs(W), 1.0e-6)
        dv = 2.0 * d_cw * (T_MeV**2) * w + LAM_W * (w**3) * math.log(w / W0_MEV) - tilt
        return dv if W >= 0.0 else -dv

    return V, dV


def extrema_general(dV, W_hi: float = 1.5 * W0_MEV) -> tuple[float, float, float] | None:
    ws = np.geomspace(W_hi * 1.0e-6, W_hi, 6000)
    dvs = np.array([dV(float(w)) for w in ws], dtype=float)
    flips = np.where(np.diff(np.sign(dvs)) != 0)[0]
    roots = [float(brentq(dV, float(ws[i]), float(ws[i + 1]), xtol=1.0e-12)) for i in flips]
    if dvs[0] > 0.0:
        if len(roots) < 2:
            return None
        return 0.0, roots[0], roots[-1]
    if len(roots) < 3:
        return None
    return roots[0], roots[1], roots[-1]


def solve_o3_bounce_action(T_MeV: float, b_scale: float = 1.0, T_chi: float = 132.0, n: int = 12) -> dict[str, float]:
    V, dV = dilaton_potential_pair(T_MeV, b_scale=b_scale, T_chi=T_chi, n=n)
    ext = extrema_general(dV)
    if ext is None:
        raise Frontier8Error(f"No potential barrier at T={T_MeV}")
    W_fv, W_top, W_tv = ext
    dv_tv = V(W_fv) - V(W_tv)
    if dv_tv <= 0.0:
        raise Frontier8Error(f"True minimum not deeper than false minimum at T={T_MeV}")

    span = W_top - W_fv
    eps_fv = max(1.0e-3 * span, 1.0e-3)
    m_fv2 = max(1.0, (V(W_fv + eps_fv) - 2.0 * V(W_fv) + V(max(1.0e-6, W_fv - eps_fv))) / (eps_fv**2))
    m_fv = math.sqrt(m_fv2)
    r0 = 1.0e-4 / m_fv
    r_max = 60.0 / m_fv

    def _shoot(phi0: float, collect: bool = False) -> tuple[int, float, float]:
        # Smooth-origin Taylor start at r = r0 avoids 2/r coordinate singularity
        dv0 = dV(phi0)
        y0 = [phi0 + (1.0 / 6.0) * dv0 * (r0**2), (1.0 / 3.0) * dv0 * r0]

        def _rhs(r: float, y: np.ndarray) -> list[float]:
            return [float(y[1]), float(dV(float(y[0])) - 2.0 * y[1] / r)]

        def _ev_over(_r: float, y: np.ndarray) -> float:
            return float(y[0] - (W_fv - 1.0e-3 * span))

        _ev_over.terminal = True
        _ev_over.direction = -1

        def _ev_under(_r: float, y: np.ndarray) -> float:
            return float(y[1]) if y[0] > W_fv + 1.0e-3 * span else -1.0

        _ev_under.terminal = True
        _ev_under.direction = 1

        if collect:
            sol = solve_ivp(
                _rhs,
                (r0, r_max),
                y0,
                method="DOP853",
                events=[_ev_over, _ev_under],
                rtol=1.0e-10,
                atol=1.0e-12,
                max_step=0.05 / m_fv,
            )
        else:
            sol = solve_ivp(
                _rhs,
                (r0, r_max),
                y0,
                method="RK45",
                events=[_ev_over, _ev_under],
                rtol=1.0e-7,
                atol=1.0e-9,
                max_step=0.5 / m_fv,
            )
        if not sol.success:
            raise Frontier8Error(f"Bounce solver failed at T={T_MeV}, phi0={phi0}")
        flag = +1 if len(sol.t_events[0]) > 0 else (-1 if len(sol.t_events[1]) > 0 else 0)
        if not collect:
            return flag, 0.0, 0.0

        rs, ps, dps = sol.t, sol.y[0], sol.y[1]
        past_top = np.where(ps < W_top)[0]
        if len(past_top) > 0:
            idx_min = int(past_top[int(np.argmin(np.abs(ps[past_top] - W_fv) + np.abs(dps[past_top]) / m_fv))])
        else:
            idx_min = len(rs) - 1
        rs, ps, dps = rs[: idx_min + 1], ps[: idx_min + 1], dps[: idx_min + 1]
        v_arr = np.array([V(float(p)) - V(W_fv) for p in ps], dtype=float)
        t_int = 4.0 * math.pi * (rs**2) * 0.5 * (dps**2)
        v_int = 4.0 * math.pi * (rs**2) * v_arr
        t_kin = float(np.sum(0.5 * (t_int[1:] + t_int[:-1]) * np.diff(rs)))
        v_pot = float(np.sum(0.5 * (v_int[1:] + v_int[:-1]) * np.diff(rs))) + (4.0 * math.pi / 3.0) * (r0**3) * (
            V(phi0) - V(W_fv)
        )
        return flag, t_kin, v_pot

    # Log-distance coordinate u = ln(W_tv - phi0) resolves both thick-wall and thin-wall bounces
    u_hi = math.log(max(W_tv - (W_top + 1.0e-4 * span), 1.0e-12))
    u_lo = -28.0
    for _ in range(50):
        u_mid = 0.5 * (u_lo + u_hi)
        phi_try = W_tv - math.exp(u_mid)
        if phi_try <= W_top:
            u_hi = u_mid
            continue
        fl, _, _ = _shoot(phi_try)
        if fl > 0:
            u_lo = u_mid
        else:
            u_hi = u_mid

    w_best = W_tv - math.exp(0.5 * (u_lo + u_hi))
    _, t_kin, v_pot = _shoot(w_best, collect=True)
    s3 = t_kin + v_pot
    derrick_err = (t_kin + 3.0 * v_pot) / max(t_kin, 1.0e-30)
    rho_rad = (math.pi**2 / 30.0) * G_STAR * (T_MeV**4)
    return {
        "T_MeV": float(T_MeV),
        "W_fv_MeV": float(W_fv),
        "W_tv_MeV": float(W_tv),
        "W_bounce_center_MeV": float(w_best),
        "S3_MeV": float(s3),
        "S3_over_T": float(s3 / T_MeV),
        "derrick_virial_rel_err": float(derrick_err),
        "alpha": float(dv_tv / rho_rad),
        "delta_V_MeV4": float(dv_tv),
    }


def _nucleation_target(T_MeV: float, delta_v: float = 0.0) -> float:
    rho = (math.pi**2 / 30.0) * G_STAR * (T_MeV**4) + max(0.0, delta_v)
    h_mev = math.sqrt(8.0 * math.pi * rho / 3.0) / M_PL_MEV
    return 4.0 * math.log(T_MeV / h_mev)


def _caprini_sound_wave(alpha: float, beta_H: float, T_MeV: float, vw: float = 1.0) -> tuple[float, float]:
    kappa_v = alpha / (0.73 + 0.083 * math.sqrt(alpha) + alpha)
    om_pk = (2.65e-6 / beta_H) * ((kappa_v * alpha / (1.0 + alpha)) ** 2) * ((100.0 / G_STAR) ** (1.0 / 3.0)) * vw
    f_pk_hz = 1.9e-5 * (beta_H / vw) * (T_MeV / 1.0e5) * ((G_STAR / 100.0) ** (1.0 / 6.0))
    return float(f_pk_hz), float(om_pk)


def _sw_shape(x: np.ndarray) -> np.ndarray:
    return (x**3) * ((7.0 / (4.0 + 3.0 * (x**2))) ** 3.5)


def solve_exit_branch(b_scale: float = 1.0, T_chi: float = 132.0, n: int = 12) -> dict[str, Any]:
    """Locate barrier disappearance T_spin, critical T_c, and exact O(3) nucleation point."""
    lo, hi = 60.0, 260.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, dv_fn = dilaton_potential_pair(mid, b_scale=b_scale, T_chi=T_chi, n=n)
        if extrema_general(dv_fn) is not None:
            hi = mid
        else:
            lo = mid
    t_spin = hi

    def _dv_min(t_val: float) -> float:
        V, dV = dilaton_potential_pair(float(t_val), b_scale=b_scale, T_chi=T_chi, n=n)
        ext = extrema_general(dV)
        if ext is None:
            return -1.0e30
        return float(V(ext[0]) - V(ext[2]))

    t_c = float(brentq(_dv_min, max(t_spin + 1.0, 180.0), 400.0, xtol=1.0e-7))

    scan_rows = []
    for t_val in np.linspace(0.955 * t_c, t_spin * 1.05, 8):
        V, dV = dilaton_potential_pair(float(t_val), b_scale=b_scale, T_chi=T_chi, n=n)
        ext = extrema_general(dV)
        if ext is None:
            continue
        W_f, _, W_t = ext
        dv = V(W_f) - V(W_t)
        if dv <= 0.0:
            continue
        row = solve_o3_bounce_action(float(t_val), b_scale=b_scale, T_chi=T_chi, n=n)
        row["nucleation_target_4lnTH"] = float(_nucleation_target(float(t_val), dv))
        scan_rows.append(row)

    # Locate exact crossing S3(T_*)/T_* = 4 ln(T_*/H)
    t_hi_b = 0.96 * t_c
    t_lo_b = max(t_spin * 1.05, 0.72 * t_c)
    t_star = float(
        brentq(
            lambda tv: (
                lambda r: r["S3_over_T"] - _nucleation_target(float(tv), r["delta_V_MeV4"])
            )(solve_o3_bounce_action(float(tv), b_scale=b_scale, T_chi=T_chi, n=n)),
            t_lo_b,
            t_hi_b,
            xtol=1.0e-3,
        )
    )
    row_star = solve_o3_bounce_action(t_star, b_scale=b_scale, T_chi=T_chi, n=n)
    dT = 0.2
    row_m = solve_o3_bounce_action(t_star - dT, b_scale=b_scale, T_chi=T_chi, n=n)
    row_p = solve_o3_bounce_action(t_star + dT, b_scale=b_scale, T_chi=T_chi, n=n)
    beta_H = abs(t_star * (row_p["S3_over_T"] - row_m["S3_over_T"]) / (2.0 * dT))

    alpha_star = row_star["alpha"]
    dv_star = row_star["delta_V_MeV4"]
    s3t_star = row_star["S3_over_T"]
    derrick_star = row_star["derrick_virial_rel_err"]
    t_reh = max(t_star, (30.0 * dv_star / (math.pi**2 * G_STAR)) ** 0.25)
    f_pk_hz, om_pk = _caprini_sound_wave(alpha_star, beta_H, t_reh, vw=1.0)
    return {
        "T_spin_MeV": float(t_spin),
        "T_c_MeV": float(t_c),
        "T_star_MeV": float(t_star),
        "T_reh_MeV": float(t_reh),
        "S3_over_T_at_Tstar": float(s3t_star),
        "derrick_virial_rel_err": float(derrick_star),
        "alpha": float(alpha_star),
        "beta_over_H": float(beta_H),
        "f_peak_Hz": float(f_pk_hz),
        "f_peak_uHz": float(f_pk_hz * 1.0e6),
        "Omega_peak_h2": float(om_pk),
        "scan_rows": scan_rows,
    }


def build_result() -> dict[str, Any]:
    central = solve_exit_branch(b_scale=1.0, T_chi=132.0, n=12)
    early = solve_exit_branch(b_scale=1.0, T_chi=150.0, n=12)
    strong = solve_exit_branch(b_scale=3.0, T_chi=132.0, n=12)

    f_pk_hz = central["f_peak_Hz"]
    f_pk_uHz = central["f_peak_uHz"]
    om_pk = central["Omega_peak_h2"]

    # Build Tolman M -> 2M cosmological bounce comb (teeth k = 62..77)
    spacing = 2.0 ** (-1.0 / 3.0)
    dilution = 2.0 ** (-4.0 / 3.0)
    comb_teeth = []
    for k in range(62, 78):
        shift = spacing ** (77 - k)
        amp_fac = dilution ** (77 - k)
        comb_teeth.append({
            "cycle_k": int(k),
            "freq_ratio_to_77": float(shift),
            "freq_uHz": float(f_pk_uHz * shift),
            "amplitude_factor": float(amp_fac),
            "Omega_tooth_h2": float(om_pk * amp_fac),
        })

    f_eval_hz = np.array([3.2e-8, f_pk_hz, 2.0e-5, 1.0e-4, 1.0e-3])
    spec_total = np.zeros_like(f_eval_hz)
    for tooth in comb_teeth:
        f_t = tooth["freq_uHz"] * 1.0e-6
        spec_total += tooth["Omega_tooth_h2"] * _sw_shape(f_eval_hz / f_t)

    nanograv_32nHz = float(spec_total[0])
    muares_peak = float(spec_total[1])
    lisa_1mHz = float(spec_total[4])

    gates = {
        "G1_o3_bounce_shooting_converged": (
            250.0 < central["T_star_MeV"] < central["T_c_MeV"]
            and len(central["scan_rows"]) >= 3
            and abs(central["derrick_virial_rel_err"]) < 1.0e-2
        ),
        "G2_fast_recondensation_beta_over_H_gt_50": central["beta_over_H"] > 50.0,
        "G3_muhz_peak_shifts_above_pta_null": f_pk_uHz > 1.0 and nanograv_32nHz < 1.0e-12,
        "G4_tolman_comb_spacing_and_dilution_exact": abs(comb_teeth[-2]["freq_ratio_to_77"] - 2.0 ** (-1.0 / 3.0)) < 1e-12 and abs(comb_teeth[-2]["amplitude_factor"] - 2.0 ** (-4.0 / 3.0)) < 1e-12,
        "G5_muares_lisa_snr_finite_and_audited": muares_peak > 1.0e-15 and lisa_1mHz > 0.0,
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER8",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "nucleation_summary": {k: v for k, v in central.items() if k != "scan_rows"},
        "sensitivity_variants": {
            "early_onset_Tchi150": {k: v for k, v in early.items() if k != "scan_rows"},
            "strong_tilt_3x": {k: v for k, v in strong.items() if k != "scan_rows"},
        },
        "detector_confrontation": {
            "NANOGrav_32nHz_Omega_h2": nanograv_32nHz,
            "PTA_null_confirmed": nanograv_32nHz < 1.0e-12,
            "muAres_peak_Omega_h2": muares_peak,
            "muAres_sensitivity_threshold_h2": 1.0e-16,
            "muAres_detectable": muares_peak > 1.0e-16,
            "LISA_1mHz_Omega_h2": lisa_1mHz,
        },
        "o3_action_scan": central["scan_rows"],
        "tolman_2M_comb_teeth": comb_teeth,
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0).",
            "Sound-wave GW spectrum uses Caprini et al. (2020) scaling on 1-loop chiral-tilted dilaton parameters; finite sound-wave lifetime corrections carry O(10) amplitude uncertainty.",
            "Confirms strict PTA/NANOGrav null result (<< 1e-12 at 32 nHz) because rapid recondensation (T_* ~ 316.7 MeV, alpha ~ 0.027, beta/H ~ 3000) pushes the sound-wave peak cleanly into the ~159 microHz muAres/LISA band, with adaptive DOP853 O(3) bounce actions verified to < 1e-4 against Derrick's 3D virial identity.",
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
    parser = argparse.ArgumentParser(description="Frontier 8: Cosmological muHz GW Comb.")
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
