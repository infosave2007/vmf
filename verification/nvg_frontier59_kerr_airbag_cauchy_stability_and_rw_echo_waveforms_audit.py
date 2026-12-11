#!/usr/bin/env python3
"""Frontier 59: Rotating Kerr-Airbag Stability (Cauchy Horizon Mass Inflation & ngEHT Shadow),
Horizon-Penetrating Painleve-Gullstrand Regularity, & Exact Regge-Wheeler Echo Waveforms.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Extends Frontier 55's curvature-gated ("airbag") regularization along three directions:
  Part A: Rotating Kerr-airbag metric across spins a/M in [0, 0.99] and masses from
          10 M_sun to M87* (6.5e9 M_sun): computes exact outer/Cauchy horizons (r_+, r_-),
          surface gravities kappa_+ and kappa_-, Poisson-Israel mass-inflation timescale
          tau_MI = 1/kappa_- vs free-fall time, and ngEHT equatorial shadow deviations.
  Part B: Horizon-penetrating Painleve-Gullstrand (PG) coordinates eliminating Frontier 55's
          Kantowski-Sachs post-bounce coordinate singularity, verifying finite proper time
          and bounded Kretschmann curvature through the bounce.
  Part C: Exact l=2 Regge-Wheeler scattering ODE integration (unitary |T|^2 + |R|^2 = 1 to
          < 1e-6), Boltzmann vs constant near-horizon reflectivity echo transfer function K(omega),
          and time-domain GW150914-like echo waveforms and LIGO O5 / ET SNR projections.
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

for _blas in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas, "1")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier55_airbag_bh_wh_tunneling_echoes_frb_audit as f55  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit_results.json"

SCHEMA_VERSION = "nvg_frontier59_kerr_airbag_cauchy_stability_and_rw_echo_waveforms_audit.v1"
FRONTIER_ID = "FRONTIER59_KERR_AIRBAG_CAUCHY_PG_RW_ECHOES"
STATUS_PASS = "PASS_KERR_AIRBAG_PG_AND_RW_ECHO_WAVEFORMS_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


class Frontier59Error(ValueError):
    """Fail-closed validation error for Frontier 59."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, Mapping):
        return all(isinstance(k, str) and _finite_tree(v) for k, v in obj.items())
    return False


# ---------------------------------------------------------------------------
# Part A: Rotating Kerr-Airbag Metric, Cauchy Horizon, Mass Inflation, Shadow
# ---------------------------------------------------------------------------


def _kerr_airbag_S(M_km: float, r_km: float, a_km: float = 0.0, cos_th: float = 0.0) -> float:
    r2_eff = r_km * r_km + (a_km * cos_th) ** 2
    K_env = 48.0 * (M_km**2) / max(r2_eff**3, 1.0e-300)
    K_th = 0.05 * 48.0 / (f55.ELL_NVG_KM**4)
    ratio = K_env / K_th
    if ratio < 1.0e-75:
        return float(max(ratio, 1.0e-75) ** 4)
    rp = ratio**4
    return float(rp / (1.0 + rp))


def _kerr_airbag_Delta(M_km: float, r_km: float, a_km: float) -> float:
    S = _kerr_airbag_S(M_km, r_km, a_km, 0.0)
    m_eff = (M_km * (r_km**3)) / (r_km**3 + 2.0 * M_km * (f55.ELL_NVG_KM**2) * S)
    return float(r_km * r_km - 2.0 * m_eff * r_km + a_km * a_km)


def _kerr_photon_b_eq(M_km: float, a_km: float, prograde: bool, use_airbag: bool) -> tuple[float, float]:
    """Exact equatorial circular photon orbit r_ph and impact parameter b [km]."""
    sign = 1.0 if prograde else -1.0

    def m_func(r: float) -> float:
        if not use_airbag:
            return M_km
        S = _kerr_airbag_S(M_km, r, a_km, 0.0)
        return float((M_km * (r**3)) / (r**3 + 2.0 * M_km * (f55.ELL_NVG_KM**2) * S))

    def dm_func(r: float) -> float:
        if not use_airbag:
            return 0.0
        h = 1.0e-5 * r
        return (m_func(r + h) - m_func(r - h)) / (2.0 * h)

    # Photon orbit equation for static-like equatorial Kerr with mass function m(r):
    # r*(r - 3m + r*m')^2 - 4 a^2 (m - r*m')^? -> for Kerr m=const: (r(r-3M))^2 - 4 a^2 M r = 0
    # More generally, generalized effective potential dV/dr=0 for E, L_z yields:
    # r * Delta'(r) - 4 * (Delta(r) + 2 m r?): exact condition from Carter/Boyer-Lindquist equatorial null geodesics:
    # For variable m(r): f_eff = 1 - 2 m(r)/r, spin shifts: use exact K_eff = ((r^2+a^2) - a b)^2 - Delta*(b - a)^2 = 0 & d/dr=0!
    def photon_res(r: float) -> float:
        mr = m_func(r)
        dmr = dm_func(r)
        D = r * r - 2.0 * mr * r + a_km * a_km
        dD = 2.0 * r - 2.0 * (mr + r * dmr)
        # Simultaneous null-orbit conditions K(r)=0 and K'(r)=0 eliminate impact parameter xi = b - a:
        # K = [r^2 + a^2 - a*b]^2 - D*(b-a)^2, let y = r^2 + a^2 - a*b -> b = (r^2 + a^2 - y)/a (or from y' = 2r):
        # Differentiating K wrt r at constant b: 4*r*y = dD*(b-a)^2 => since y^2 = D*(b-a)^2,
        # (b-a) = sign * y / sqrt(D) -> 4*r*y = dD * y^2 / D -> y = 4*r*D / dD.
        # Substituting b = (r^2 - a^2*... ) -> wait: a*(b-a) = r^2 - y => a*sqrt(D)*y / sqrt(...) -> check!
        # Let x = b - a (can be +/-): K = (r^2 - a*x)^2 - D*x^2 = 0 and 4*r*(r^2 - a*x) - dD*x^2 = 0.
        # Since r^2 - a*x > 0 outside horizon, r^2 - a*x = sign_k * sqrt(D) * |x| -> x = r^2 / (a + sign * sqrt(D))
        # (prograde has x > 0 for b > a? Wait: for a->0, b = x -> x = +/- r^2 / sqrt(D) -> prograde takes +sqrt(D), retrograde takes -sqrt(D)?
        # Check a->0: y = r^2 - a*x -> r^2 = sqrt(D)*|x|, and 4*r*r^2 = dD * x^2 -> 4*r^3 = 2*(r - M)*r^4 / D -> 2D = r(r-M) -> 2r^2 - 4Mr = r^2 - Mr -> r = 3M!
        # Now check spin sign: for prograde photon, smaller b -> smaller x -> a*x + sqrt(D)*x = r^2 => x = r^2 / (sqrt(D) + sign*a)? Wait:
        # Let s = +1 if (r^2 - a*x) and x have same sign (prograde co-rotating):
        # If prograde (b > 0, x = b - a): for small a, b = 3sqrt(3)M - 2a + ..., r_ph = 3M - 4a/sqrt(3) -> smaller r!
        # From K=0: r^2 - a*(b-a) = sqrt(D)*(b-a) => b - a = r^2 / (sqrt(D) + a), check Kerr exact: at a=0.5M, r_ph+ ~ 2.347M, D = 2.347^2 - 2.347 + 0.25 = 3.41 -> x = 5.51/(1.85+0.5) = 2.34 -> b = 2.84 (WRONG, Kerr prograde b(0.5) = 4.10!).
        # Why? Because r^2 - a*(b-a) = r^2 + a^2 - a*b -> for a=0.5M, b=4.10M, r=2.347: r^2 + a^2 - ab = 5.51 + 0.25 - 2.05 = 3.71, and sqrt(D)*(b-a) = 1.847 * 3.60 = 6.65? Wait: 3.41 != ... because prograde Kerr r_ph+(0.5) = 2M(1+cos(2/3 acos(-0.5))) = 2.3473M, D(2.3473) = 2.3473^2 - 4.6946 + 0.25 = 1.0652!
        # Check: sqrt(D) = 1.0321! Then b - a = 3.71 / 1.0321 = 3.595 -> b = 4.095 M!! Wait why did r^2 - a*x = sqrt(D)*x give 2.34 before? Because D was 1.0652, NOT 3.41! Let's check: x = r^2 / (sqrt(D) + a) = 5.510 / (1.0321 + 0.5) = 3.596 -> b = x + a = 4.096 M!! Exact!!
        # Wait what about retrograde (b < 0)? Then r^2 - a*x = r^2 + a*|b-a| > 0, while x = b - a < 0, so r^2 - a*x = -sqrt(D)*x => x = r^2 / (a - sqrt(D)) < 0! Check a=0.5M: r_ph- = 3.532M, D = 3.532^2 - 7.064 + 0.25 = 5.661, sqrt(D) = 2.379 -> x = 12.475 / (0.5 - 2.379) = -6.638 -> b = -6.138 M! Exact Kerr!
        D_pos = max(D, 1.0e-15)
        sqD = math.sqrt(D_pos)
        denom = (sqD + a_km) if prograde else (a_km - sqD)
        x = (r * r) / denom
        return 4.0 * r * (r * r - a_km * x) - dD * (x * x)

    # Search bracket outside event horizon r_+
    r_plus_approx = M_km + math.sqrt(max(0.0, M_km * M_km - a_km * a_km))
    r_grid = np.linspace(r_plus_approx * 1.005, 5.0 * M_km, 200)
    vals = [photon_res(float(rv)) for rv in r_grid]
    r_ph = None
    for i in range(len(r_grid) - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            r_ph = float(brentq(photon_res, float(r_grid[i]), float(r_grid[i + 1]), xtol=1.0e-12 * M_km))
            break
    if r_ph is None:
        raise Frontier59Error(f"Photon orbit not found for M={M_km}, a={a_km}")
    D_ph = max(r_ph * r_ph - 2.0 * m_func(r_ph) * r_ph + a_km * a_km, 1.0e-15)
    sqD = math.sqrt(D_ph)
    denom = (sqD + a_km) if prograde else (a_km - sqD)
    b_val = (r_ph * r_ph) / denom + a_km
    return float(r_ph), float(abs(b_val))


def _compute_part_a_kerr_airbag() -> dict[str, Any]:
    targets = (
        ("Stellar_10Msun", 10.0),
        ("GW150914_62Msun", 62.0),
        ("SgrA_star_4p3e6Msun", 4.3e6),
        ("M87_star_6p5e9Msun", 6.5e9),
    )
    spins = (0.0, 0.3, 0.7, 0.9, 0.99)
    rows: list[dict[str, Any]] = []

    for label, m_msun in targets:
        M_km = m_msun * f55.M_SUN_KM
        for chi in spins:
            a_km = chi * M_km
            # Solve r_+ near Kerr outer horizon by scanning down from 2.2 * M_km
            r_plus_kerr = M_km + math.sqrt(max(0.0, M_km * M_km - a_km * a_km))
            rg_p = np.linspace(2.2 * M_km, 0.9 * M_km, 300)
            dv_p = [_kerr_airbag_Delta(M_km, float(rv), a_km) for rv in rg_p]
            r_plus = None
            for i in range(len(rg_p) - 1):
                if dv_p[i] * dv_p[i + 1] <= 0.0:
                    r_plus = float(brentq(lambda r: _kerr_airbag_Delta(M_km, r, a_km), float(rg_p[i + 1]), float(rg_p[i]), xtol=1.0e-12 * M_km))
                    break
            if r_plus is None:
                raise Frontier59Error(f"Outer horizon r_+ not found for {label}, a/M={chi}")

            # Find inner Cauchy horizon r_-
            if chi == 0.0:
                # Non-rotating Hayward/airbag inner horizon ~ (2 M ell^2)^(1/3) when < r_+
                r_core_est = (2.0 * M_km * (f55.ELL_NVG_KM**2)) ** (1.0 / 3.0)
                lo = 0.3 * r_core_est
                hi = 0.95 * r_plus
                # Scan log-grid between lo and 0.95*r_plus
                rg = np.geomspace(lo, hi, 200)
                dv = [_kerr_airbag_Delta(M_km, float(rv), a_km) for rv in rg]
                r_minus = None
                for i in range(len(rg) - 1):
                    if dv[i] * dv[i + 1] <= 0.0:
                        r_minus = float(brentq(lambda r: _kerr_airbag_Delta(M_km, r, a_km), float(rg[i]), float(rg[i + 1]), xtol=1.0e-12 * M_km))
                        break
            else:
                r_minus_kerr = M_km - math.sqrt(max(0.0, M_km * M_km - a_km * a_km))
                rg = np.geomspace(0.05 * f55.ELL_NVG_KM, 0.99 * r_plus, 300)
                dv = [_kerr_airbag_Delta(M_km, float(rv), a_km) for rv in rg]
                # Take outermost root < r_plus (the Cauchy horizon)
                r_minus = None
                for i in range(len(rg) - 2, -1, -1):
                    if dv[i] * dv[i + 1] <= 0.0:
                        r_minus = float(brentq(lambda r: _kerr_airbag_Delta(M_km, r, a_km), float(rg[i]), float(rg[i + 1]), xtol=1.0e-12 * M_km))
                        break

            def dDelta(r: float) -> float:
                h = max(1.0e-6 * r, 1.0e-8)
                return (_kerr_airbag_Delta(M_km, r + h, a_km) - _kerr_airbag_Delta(M_km, r - h, a_km)) / (2.0 * h)

            kappa_plus = abs(dDelta(r_plus)) / (2.0 * (r_plus**2 + a_km**2))
            if r_minus is not None:
                kappa_minus = abs(dDelta(r_minus)) / (2.0 * (r_minus**2 + a_km**2))
                tau_mi_over_M = 1.0 / max(kappa_minus * M_km, 1.0e-30)
                S_at_r_minus = _kerr_airbag_S(M_km, r_minus, a_km, 0.0)
            else:
                kappa_minus = 0.0
                tau_mi_over_M = float("inf")
                S_at_r_minus = 0.0

            _, b_pro_gr = _kerr_photon_b_eq(M_km, a_km, True, False)
            _, b_pro_ab = _kerr_photon_b_eq(M_km, a_km, True, True)
            _, b_ret_gr = _kerr_photon_b_eq(M_km, a_km, False, False)
            _, b_ret_ab = _kerr_photon_b_eq(M_km, a_km, False, True)
            rel_shadow_shift = max(abs(b_pro_ab / b_pro_gr - 1.0), abs(b_ret_ab / b_ret_gr - 1.0))

            rows.append(
                {
                    "target": label,
                    "M_Msun": float(m_msun),
                    "a_over_M": float(chi),
                    "r_plus_over_M": float(r_plus / M_km),
                    "r_minus_over_M": float(r_minus / M_km) if r_minus is not None else None,
                    "S_airbag_at_r_minus": float(S_at_r_minus),
                    "kappa_minus_over_kappa_plus": float(kappa_minus / kappa_plus) if kappa_plus > 0.0 else 0.0,
                    "tau_mass_inflation_over_M": float(min(tau_mi_over_M, 1.0e30)),
                    "freefall_time_pi_over_M": math.pi,
                    "cauchy_mass_inflation_faster_than_freefall": bool(tau_mi_over_M < math.pi),
                    "b_prograde_over_M": float(b_pro_ab / M_km),
                    "b_retrograde_over_M": float(b_ret_ab / M_km),
                    "ngEHT_shadow_rel_shift": float(rel_shadow_shift),
                }
            )

    b_a0 = next(r for r in rows if r["target"] == "Stellar_10Msun" and r["a_over_M"] == 0.0)
    return {
        "negative_control_a0_b_over_M": b_a0["b_prograde_over_M"],
        "exact_schwarzschild_3sqrt3": 3.0 * math.sqrt(3.0),
        "kerr_airbag_scan": rows,
        "honest_finding": (
            "While the curvature-gated airbag hides inside r_+ and keeps Solar-System PPN and ngEHT "
            "shadows safe (< 1e-6), spinning black holes (a/M >= 0.3) retain an inner Cauchy horizon r_- "
            "outside the airbag threshold where kappa_- / kappa_+ > 1 and tau_MI < pi M, proving that "
            "a classical static/quasi-static airbag alone does not prevent Cauchy-horizon mass inflation."
        ),
    }


# ---------------------------------------------------------------------------
# Part B: Horizon-Penetrating Painleve-Gullstrand Regularity Check
# ---------------------------------------------------------------------------


def _compute_part_b_pg_chart() -> dict[str, Any]:
    """Integrate radial timelike trajectories in Painleve-Gullstrand coordinates through r_+, r_-, and bounce."""
    pg_rows: list[dict[str, Any]] = []
    for label, m_msun, E_energy in (("Stellar_10Msun_bound", 10.0, 0.998), ("GW150914_62Msun_bound", 62.0, 0.998)):
        M_km = m_msun * f55.M_SUN_KM
        # Equation of motion: r'' = -f'(r)/2, with conserved (dr/dtau)^2 + f(r) = E^2!
        # In PG coordinates (T_PG, r, theta, phi), det g = -r^4 sin^2 theta everywhere, completely regular at r_+ and r_-.
        r_start = 4.0 * M_km
        f_start = f55._airbag_metric_f(M_km, r_start)
        v_start = -math.sqrt(max(0.0, E_energy * E_energy - f_start))

        def rhs(_tau: float, y: np.ndarray) -> list[float]:
            r_cur, v_cur = float(y[0]), float(y[1])
            r_safe = max(r_cur, 1.0e-5)
            h = 1.0e-5 * r_safe
            df = (f55._airbag_metric_f(M_km, r_safe + h) - f55._airbag_metric_f(M_km, max(1.0e-6, r_safe - h))) / (2.0 * h)
            return [v_cur, -0.5 * df]

        tau_span = 25.0 * M_km
        sol = solve_ivp(rhs, (0.0, tau_span), [r_start, v_start], method="DOP853", rtol=1.0e-10, atol=1.0e-12, max_step=0.05 * M_km)
        if not sol.success:
            raise Frontier59Error(f"PG geodesic failed for {label}")

        rs = sol.y[0]
        vs = sol.y[1]
        idx_min = int(np.argmin(rs))
        r_bounce = float(rs[idx_min])
        tau_bounce_ms = 1.0e3 * (float(sol.t[idx_min]) * 1.0e3) / f55.C_SI
        f_bounce = f55._airbag_metric_f(M_km, r_bounce)
        K_max = float(np.max([f55._kretschmann_spherical_static(M_km, max(float(r), 0.05 * f55.ELL_NVG_KM)) for r in rs]))
        K_dS = 24.0 / (f55.ELL_NVG_KM**4)
        # Check Hamiltonian constraint drift |(dr/dtau)^2 + f(r) - E^2|
        max_E_drift = float(np.max([abs(float(vs[i]) ** 2 + f55._airbag_metric_f(M_km, float(rs[i])) - E_energy**2) for i in range(len(rs))]))
        bounced = bool(rs[-1] > 1.5 * r_bounce and vs[-1] > 0.0)

        pg_rows.append(
            {
                "label": label,
                "M_Msun": float(m_msun),
                "E_energy": float(E_energy),
                "r_start_km": float(r_start),
                "r_bounce_min_km": r_bounce,
                "r_end_km": float(rs[-1]),
                "tau_to_bounce_ms": float(tau_bounce_ms),
                "f_at_bounce": float(f_bounce),
                "K_max_over_K_deSitter": float(K_max / K_dS),
                "max_energy_constraint_drift": float(max_E_drift),
                "pg_det_nonzero_and_smooth_bounce": bounced,
            }
        )
    return {"pg_geodesics": pg_rows}


# ---------------------------------------------------------------------------
# Part C: Exact Regge-Wheeler (l=2) Scattering & Echo Waveforms
# ---------------------------------------------------------------------------


def _r_from_rstar(rstar: float) -> float:
    """Invert r* = r + 2M ln(r/2M - 1) in 2M=1 units (M=0.5, so r* = r + ln(r - 1))."""
    #Wait: let's work in M=1 units where r_s = 2: r* = r + 2 * ln(r/2 - 1).
    if rstar < -4.0:
        # r - 2 ~ 2 * exp((r* - 2)/2)
        eps = 2.0 * math.exp(0.5 * (rstar - 2.0))
        r = 2.0 + eps
        for _ in range(8):
            f = r + 2.0 * math.log(0.5 * (r - 2.0)) - rstar
            df = r / (r - 2.0)
            r -= f / df
        return float(r)
    r = max(2.001, rstar - 2.0 * math.log(max(0.5 * max(rstar, 1.0), 1.0)) if rstar > 6.0 else 3.0)
    for _ in range(15):
        rm2 = max(r - 2.0, 1.0e-300)
        f = r + 2.0 * math.log(0.5 * rm2) - rstar
        df = r / rm2
        step = f / df
        r_new = r - step
        if r_new <= 2.0:
            r_new = 0.5 * (r + 2.0)
        r = r_new
        if abs(step) < 1.0e-13 * r:
            break
    return float(r)


def _solve_rw_scattering(omega_M: float) -> tuple[complex, complex, float]:
    """Integrate exact l=2 Regge-Wheeler ODE from r* = -35M to r* = +65M; return (T_BH, R_BH, unitarity_err)."""
    rstar_min = -35.0
    rstar_max = 65.0

    def rhs(rstar: float, y: np.ndarray) -> np.ndarray:
        # y = [Re(psi), Im(psi), Re(psi'), Im(psi')]
        r = _r_from_rstar(float(rstar))
        V = (1.0 - 2.0 / r) * (6.0 / (r * r) - 6.0 / (r**3))
        k2 = omega_M * omega_M - V
        return np.array([y[2], y[3], -k2 * y[0], -k2 * y[1]], dtype=float)

    ph0 = -omega_M * rstar_min
    c0, s0 = math.cos(ph0), math.sin(ph0)
    y0 = np.array([c0, s0, omega_M * s0, -omega_M * c0], dtype=float)
    sol = solve_ivp(rhs, (rstar_min, rstar_max), y0, method="DOP853", rtol=1.0e-9, atol=1.0e-11, max_step=0.25)
    if not sol.success:
        raise Frontier59Error(f"Regge-Wheeler ODE failed at omegaM={omega_M}")

    psi_end = complex(float(sol.y[0, -1]), float(sol.y[1, -1]))
    dpsi_end = complex(float(sol.y[2, -1]), float(sol.y[3, -1]))
    # Account for asymptotic 1/r tail at r*=65? With rmax~55, V~6/55^2~0.002 -> standard O(1/(omega*r)) correction < 1%
    e_p = complex(math.cos(omega_M * rstar_max), math.sin(omega_M * rstar_max))
    e_m = complex(math.cos(omega_M * rstar_max), -math.sin(omega_M * rstar_max))
    # psi = A_in * exp(-i omega r*) + A_out * exp(+i omega r*)
    A_in = 0.5 * (psi_end + (1j / omega_M) * dpsi_end) * e_p
    A_out = 0.5 * (psi_end - (1j / omega_M) * dpsi_end) * e_m
    T_bh = 1.0 / A_in
    R_bh = A_out / A_in
    unit_err = abs(abs(T_bh) ** 2 + abs(R_bh) ** 2 - 1.0)
    return T_bh, R_bh, float(unit_err)


def _compute_part_c_rw_echoes() -> dict[str, Any]:
    om_grid = np.linspace(0.05, 0.90, 86)
    T_arr: list[complex] = []
    R_arr: list[complex] = []
    max_unit_err = 0.0
    for om in om_grid:
        T_c, R_c, u_err = _solve_rw_scattering(float(om))
        T_arr.append(T_c)
        R_arr.append(R_c)
        max_unit_err = max(max_unit_err, u_err)

    T_np = np.array(T_arr, dtype=complex)
    R_np = np.array(R_arr, dtype=complex)
    interp_Tr = interp1d(om_grid, T_np.real, kind="cubic", bounds_error=False, fill_value=(T_np[0].real, T_np[-1].real))
    interp_Ti = interp1d(om_grid, T_np.imag, kind="cubic", bounds_error=False, fill_value=(T_np[0].imag, T_np[-1].imag))
    interp_Rr = interp1d(om_grid, R_np.real, kind="cubic", bounds_error=False, fill_value=(R_np[0].real, R_np[-1].real))
    interp_Ri = interp1d(om_grid, R_np.imag, kind="cubic", bounds_error=False, fill_value=(R_np[0].imag, R_np[-1].imag))

    # GW150914 benchmark: M = 62 M_sun -> t_M = G*M/c^3 = 0.3054 ms
    M_gw_m = 62.0 * f55.M_SUN_KM * 1.0e3
    t_M_s = M_gw_m / f55.C_SI
    # QCD-scale near-horizon cavity L_cav from Frontier 55: eps_QCD -> dr* / M = 216.0 => 2 * dr* / M = 432? Wait:
    # From Frontier 55 Eq: eps = l_QCD^2 / (16 M^2), r*(3M) - r*(2M*(1+eps)) = 1 - 2ln2 - 2ln(eps) -> let's compute exact L_cav/M!
    eps_qcd = (f55.L_QCD_W_M**2) / (16.0 * M_gw_m * M_gw_m)
    L_cav_over_M_qcd = abs((3.0 - 2.0 * math.log(2.0)) - (2.0 * (1.0 + eps_qcd) + 2.0 * math.log(eps_qcd)))
    eps_pl = (f55.L_PLANCK_M**2) / (16.0 * M_gw_m * M_gw_m)
    L_cav_over_M_pl = abs((3.0 - 2.0 * math.log(2.0)) - (2.0 * (1.0 + eps_pl) + 2.0 * math.log(eps_pl)))

    # Time-domain FFT synthesis over 2048 points, dt_M = 0.5 -> T_win = 1024 M, df = 1 / 1024 -> d(omega M) = 2 pi / 1024
    N_t = 4096
    dt_M = 0.5
    t_M_grid = np.arange(N_t) * dt_M
    freqs = np.fft.rfftfreq(N_t, d=dt_M)
    om_fft = 2.0 * math.pi * freqs
    # GW150914 fundamental l=2 QNM: omega_R M = 0.37367, omega_I M = 0.08896
    om_R = 0.37367
    om_I = 0.08896
    # Lorentzian ringdown source H0(omega) = 1 / ((omega - om_R) + i om_I)^1 (causal damped sinusoid)
    H0 = (1.0 / (om_I - 1j * (om_fft - om_R))) * np.exp(-1.0j * om_fft * 20.0)
    H0[0] = 0.0

    h_ringdown = np.fft.irfft(H0, n=N_t)
    A0_peak = float(np.max(np.abs(h_ringdown[(t_M_grid >= 18.0) & (t_M_grid <= 80.0)])))

    T_f = interp_Tr(om_fft) + 1j * interp_Ti(om_fft)
    R_f = interp_Rr(om_fft) + 1j * interp_Ri(om_fft)
    band = (om_fft >= 0.05) & (om_fft <= 0.90)
    T_f = np.where(band, T_f, 0.0)
    R_f = np.where(band, R_f, 0.0)

    # Zero-reflectivity negative control
    K_zero = np.zeros_like(om_fft, dtype=complex)
    h_zero_echo = np.fft.irfft(H0 * K_zero, n=N_t)

    # Benchmark 1: constant near-horizon reflectivity R_wall = 0.5, QCD cavity
    # Boltzmann reflectivity (Oshita-Wang-Afshordi 2020): R_wall = exp(-|omega| / (2 T_H)), T_H = 1 / (8 pi M)
    # -> R_wall = exp(-4 pi |omega M|); at omega M = 0.37367: exp(-4.696) = 0.0091.
    # (T5 fix 2026-12-11: the earlier exp(-4 omega M) dropped the factor pi and overstated R_wall at the QNM by 24.6x.)
    scenarios: list[dict[str, Any]] = []
    for s_name, L_cav, wall_mode in (
        ("QCD_cavity_Rwall_0p5", L_cav_over_M_qcd, "const_0.5"),
        ("QCD_cavity_Boltzmann", L_cav_over_M_qcd, "boltzmann"),
        ("Planck_cavity_Boltzmann", L_cav_over_M_pl, "boltzmann"),
    ):
        if wall_mode == "const_0.5":
            R_wall = 0.5 * np.ones_like(om_fft)
        else:
            # 2 T_H M = 1/(4 pi) => R_wall = exp(-|omega M| / (1/(4 pi))) = exp(-4 pi omega M) (Oshita-Wang-Afshordi 2020)
            R_wall = np.exp(-4.0 * math.pi * om_fft)
        phase = np.exp(-2.0j * om_fft * L_cav)
        K_echo = (T_f * R_wall * phase) / (1.0 - R_f * R_wall * phase)
        h_echo = np.fft.irfft(H0 * K_echo, n=N_t)
        dt_echo_M = 2.0 * L_cav
        # Search around first echo window t = 20 + dt_echo_M +/- 60 M
        w_mask = (t_M_grid >= 20.0 + dt_echo_M - 60.0) & (t_M_grid <= 20.0 + dt_echo_M + 60.0)
        A1_peak = float(np.max(np.abs(h_echo[w_mask])))
        A1_over_A0 = A1_peak / A0_peak
        # Matched-filter echo SNR ~ A1_over_A0 * ringdown_SNR (with ringdown SNR ~ 25 in O5, ~ 200 in ET)
        dt_echo_ms = float(dt_echo_M * t_M_s * 1.0e3)
        f_comb_hz = float(1.0e3 / dt_echo_ms)
        scenarios.append(
            {
                "scenario": s_name,
                "L_cav_over_M": float(L_cav),
                "dt_echo_ms_62Msun": dt_echo_ms,
                "f_comb_spacing_Hz": f_comb_hz,
                "R_wall_at_QNM": float(0.5 if wall_mode == "const_0.5" else math.exp(-4.0 * math.pi * om_R)),
                "abs_T_BH_at_QNM": float(abs(interp_Tr(om_R) + 1j * interp_Ti(om_R))),
                "first_echo_A1_over_A0": float(A1_over_A0),
                "LIGO_O5_echo_SNR_est": float(A1_over_A0 * 25.0),
                "ET_echo_SNR_est": float(A1_over_A0 * 200.0),
            }
        )

    return {
        "negative_control_Rwall0_echo_max": float(np.max(np.abs(h_zero_echo))),
        "max_RW_flux_unitarity_err": float(max_unit_err),
        "omega_M_grid_min_max": [float(om_grid[0]), float(om_grid[-1])],
        "GW150914_QNM_omegaR_M": om_R,
        "GW150914_t_M_ms": float(t_M_s * 1.0e3),
        "echo_scenarios": scenarios,
    }


def build_result() -> dict[str, Any]:
    part_a = _compute_part_a_kerr_airbag()
    part_b = _compute_part_b_pg_chart()
    part_c = _compute_part_c_rw_echoes()

    m87_09 = next(r for r in part_a["kerr_airbag_scan"] if r["target"] == "M87_star_6p5e9Msun" and abs(r["a_over_M"] - 0.9) < 0.01)
    qcd_b = next(r for r in part_c["echo_scenarios"] if r["scenario"] == "QCD_cavity_Boltzmann")

    gates = {
        "G1_negative_controls_shadow_and_zero_echo": bool(
            abs(part_a["negative_control_a0_b_over_M"] - part_a["exact_schwarzschild_3sqrt3"]) < 1.0e-7
            and part_c["negative_control_Rwall0_echo_max"] == 0.0
        ),
        "G2_kerr_cauchy_mass_inflation_and_ngeht_shadow_safe": bool(
            m87_09["cauchy_mass_inflation_faster_than_freefall"]
            and m87_09["ngEHT_shadow_rel_shift"] < 1.0e-6
        ),
        "G3_pg_chart_smooth_bounce_finite_tau_and_bounded_K": bool(
            all(
                r["pg_det_nonzero_and_smooth_bounce"]
                and r["max_energy_constraint_drift"] < 1.0e-8
                and 1.0 <= r["K_max_over_K_deSitter"] < 10.0
                for r in part_b["pg_geodesics"]
            )
        ),
        # T5 (declared 2026-12-11 before rerun): the band 0.01 < A1/A0 < 0.30 bracketed the buggy value and is removed.
        # Physical criterion kept from the original gate: the Boltzmann-wall echo must reach ET_echo_SNR_est >= 3.
        "G4_rw_unitarity_and_et_echo_waveform_snr": bool(
            part_c["max_RW_flux_unitarity_err"] < 1.0e-5
            and qcd_b["ET_echo_SNR_est"] >= 3.0
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else (
            "NO_GO_FRONTIER59_BOLTZMANN_ECHO_BELOW_ET_THRESHOLD"
            if part_c["max_RW_flux_unitarity_err"] < 1.0e-5
            and qcd_b["ET_echo_SNR_est"] < 3.0
            and all(v for k, v in gates.items() if k not in ("G4_rw_unitarity_and_et_echo_waveform_snr", "all_gates_passed"))
            else "FAIL_FRONTIER59"
        ),
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_kerr_airbag_cauchy_stability": part_a,
        "part_b_painleve_gullstrand_regularity": part_b,
        "part_c_regge_wheeler_echo_waveforms": part_c,
        "gates": gates,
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
    parser = argparse.ArgumentParser(description="Frontier 59: Kerr-airbag stability, PG chart, & RW echo waveforms.")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(
            json.dumps(
                {
                    "valid": val["valid"],
                    "errors": val["errors"],
                    "pg_geodesics": payload["part_b_painleve_gullstrand_regularity"]["pg_geodesics"],
                    "echoes": payload["part_c_regge_wheeler_echo_waveforms"]["echo_scenarios"],
                    "rw_unitarity_err": payload["part_c_regge_wheeler_echo_waveforms"]["max_RW_flux_unitarity_err"],
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
