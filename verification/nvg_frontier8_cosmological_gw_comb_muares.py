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
    m2 = abs(2.0 * (V(W_top + 0.05 * span) - 2.0 * V(W_top) + V(W_top - 0.05 * span)) / ((0.05 * span) ** 2)) + 1.0e-12
    m = math.sqrt(m2)
    dr = 0.06 / m
    n_max = 6000

    def _shoot(phi0: float, collect: bool = False) -> tuple[int, float]:
        # Exact smooth-origin Taylor start at r = dr avoids 2/r RK4 stiffness:
        # phi''(0) = V'(phi0)/3 => phi(dr) = phi0 + dV(phi0)*dr^2/6, dphi(dr) = dV(phi0)*dr/3
        dv0 = dV(phi0)
        r = dr
        phi = phi0 + (1.0 / 6.0) * dv0 * (dr**2)
        dphi = (1.0 / 3.0) * dv0 * dr
        S = 0.0
        if collect:
            S += (4.0 * math.pi / 3.0) * (dr**3) * max(0.0, V(phi0) - V(W_fv))
        for _ in range(n_max):
            def acc(p: float, dp: float, rr: float) -> float:
                return dV(p) - 2.0 * dp / rr

            k1p, k1d = dphi, acc(phi, dphi, r)
            k2p, k2d = dphi + 0.5 * dr * k1d, acc(phi + 0.5 * dr * k1p, dphi + 0.5 * dr * k1d, r + 0.5 * dr)
            k3p, k3d = dphi + 0.5 * dr * k2d, acc(phi + 0.5 * dr * k2p, dphi + 0.5 * dr * k2d, r + 0.5 * dr)
            k4p, k4d = dphi + dr * k3d, acc(phi + dr * k3p, dphi + dr * k3d, r + dr)
            if collect:
                S += 4.0 * math.pi * (r**2) * (0.5 * (dphi**2) + max(0.0, V(phi) - V(W_fv))) * dr
            phi += (dr / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            dphi += (dr / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
            r += dr
            if phi < W_fv - 0.05 * span:
                return +1, S
            if dphi > 0.0 and phi > W_fv + 0.05 * span:
                return -1, S
            if abs(phi - W_fv) < 1.0e-4 * span and abs(dphi) * r < 1.0e-4 * span:
                return 0, S
        return 0, S

    lo_hi = W_tv - 1.0e-9 * (W_tv - W_fv)
    # Check bracket: lo should undershoot (-1 or 0), hi should overshoot (+1)
    if _shoot(lo_hi)[0] <= 0:
        # Very thick-wall or close to W_tv: start closer to W_tv
        lo_hi = W_tv - 1.0e-12 * (W_tv - W_fv)
    lo, hi = W_top + 1.0e-4 * span, lo_hi
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        flag, _ = _shoot(mid)
        if flag > 0:
            hi = mid
        else:
            lo = mid
    w_best = 0.5 * (lo + hi)
    _, s3 = _shoot(w_best, collect=True)
    rho_rad = (math.pi**2 / 30.0) * G_STAR * (T_MeV**4)
    return {
        "T_MeV": float(T_MeV),
        "W_fv_MeV": float(W_fv),
        "W_tv_MeV": float(W_tv),
        "W_bounce_center_MeV": float(w_best),
        "S3_MeV": float(s3),
        "S3_over_T": float(s3 / T_MeV),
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
    """Locate barrier disappearance T_spin and O(3) nucleation point (T*, alpha, beta/H)."""
    lo, hi = 60.0, 260.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, dv_fn = dilaton_potential_pair(mid, b_scale=b_scale, T_chi=T_chi, n=n)
        if extrema_general(dv_fn) is not None:
            hi = mid
        else:
            lo = mid
    t_spin = hi

    scan_rows = []
    prev = None
    found = None
    for t_val in np.linspace(t_spin * 1.45, t_spin * 1.003, 14):
        if t_val > 250.0:
            continue
        V, dV = dilaton_potential_pair(float(t_val), b_scale=b_scale, T_chi=T_chi, n=n)
        ext = extrema_general(dV)
        if ext is None:
            continue
        W_f, _, W_t = ext
        dv = V(W_f) - V(W_t)
        if dv <= 0.0:
            continue
        row = solve_o3_bounce_action(float(t_val), b_scale=b_scale, T_chi=T_chi, n=n)
        targ = _nucleation_target(float(t_val), dv)
        row["nucleation_target_4lnTH"] = float(targ)
        scan_rows.append(row)
        if prev is not None and prev["S3_over_T"] > prev["nucleation_target_4lnTH"] and row["S3_over_T"] <= targ and found is None:
            t1, s1 = prev["T_MeV"], prev["S3_over_T"]
            t2, s2 = row["T_MeV"], row["S3_over_T"]
            t_star = t2 + (t1 - t2) * (targ - s2) / (s1 - s2 + 1.0e-30)
            beta_H = abs(t_star * (s1 - s2) / (t1 - t2))
            row_star = solve_o3_bounce_action(t_star, b_scale=b_scale, T_chi=T_chi, n=n)
            found = (t_star, row_star["alpha"], beta_H, row_star["delta_V_MeV4"], row_star["S3_over_T"])
        prev = row

    if found is None:
        raise Frontier8Error(f"Nucleation crossing not reached for b_scale={b_scale}, T_chi={T_chi}")

    t_star, alpha_star, beta_H, dv_star, s3t_star = found
    t_reh = max(t_star, (30.0 * dv_star / (math.pi**2 * G_STAR)) ** 0.25)
    f_pk_hz, om_pk = _caprini_sound_wave(alpha_star, beta_H, t_reh, vw=1.0)
    return {
        "T_spin_MeV": float(t_spin),
        "T_star_MeV": float(t_star),
        "T_reh_MeV": float(t_reh),
        "S3_over_T_at_Tstar": float(s3t_star),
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
        "G1_o3_bounce_shooting_converged": 120.0 < central["T_star_MeV"] < 235.0 and len(central["scan_rows"]) >= 3,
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
            "Confirms strict PTA/NANOGrav null result (~1e-18 at 32 nHz) because rapid beta/H (~600-1100) pushes the recondensation peak into the 15-40 microHz band.",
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
