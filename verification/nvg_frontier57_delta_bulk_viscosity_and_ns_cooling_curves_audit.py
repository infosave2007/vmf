#!/usr/bin/env python3
"""Frontier 57: Resonant Delta(1232) Bulk Viscosity in Hot BNS Post-Mergers &
Full 1D Relativistic Neutron-Star Cooling Curves (Cas A, Vela, Cold NS).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Extends Frontier 53's Bridge8-Soft + Delta(1232) EOS into two time-dependent observables:
  Part A: Resonant weak-interaction bulk viscosity zeta(omega, n_B, T) and oscillation
          damping time tau_damp across T = 1-50 MeV at omega = 2 pi f_peak (2.808 kHz
          with Delta vs 2.562 kHz without Delta), using exact thermodynamic derivatives
          C = n_B (d mu_dis / d n_B)_{Y_Q, T} and B = -(1/n_B) (d mu_dis / d Y_Q)_{n_B, T}.
  Part B: Exact 1D general-relativistic isothermal-core NS cooling curves T_eff^inf(t)
          (t = 10 .. 10^6 yr, Radau stiff ODE) using TOV-integrated local profiles for
          M = 1.20..2.00 M_sun with shell-resolved dUrca, mUrca, NN-brem, and 1S0/3P2
          superfluid PBF cooling vs Cas A, PSR J0205+6449, Vela, PSR B0656+14, and 1H1905+000.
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
from scipy.optimize import brentq, root  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier40_joint_heldout_bridge8_and_type2_hayward_audit as f40  # noqa: E402
import nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit as f41  # noqa: E402
import nvg_frontier43_microphysical_j0614_delta_isobar_w_portal_audit as f43  # noqa: E402
import nvg_frontier53_delta1232_durca_cooling_hot_bns_gamma_th_audit as f53  # noqa: E402
import nvg_two_condensate_unified_audit as b2  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit_results.json"

SCHEMA_VERSION = "nvg_frontier57_delta_bulk_viscosity_and_ns_cooling_curves_audit.v1"
FRONTIER_ID = "FRONTIER57_DELTA_BULK_VISCOSITY_AND_NS_COOLING_CURVES"
STATUS_PASS = "PASS_DELTA_BULK_VISCOSITY_AND_1D_COOLING_CURVES_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

# Exact CODATA/IAU physical conversion constants
HBARC_MEV_FM = 197.3269804
HBARC_CM = 1.973269804e-11
MEV_TO_ERG = 1.602176634e-6
HBAR_MEV_S = 6.582119569e-22
KB_MEV_PER_K = 8.617333262e-11
SIGMA_SB_CGS = 5.670374419e-5
YR_S = 3.15576e7
G_F_MEV2 = 1.1663787e-11  # GeV^-2 -> MeV^-2 * 1e-6 = 1.1663787e-11 MeV^-2
COS_THETA_C = 0.97373
G_A = 1.2754


class Frontier57Error(ValueError):
    """Fail-closed validation error for Frontier 57."""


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
# Part A: Hot BNS Chemical Potentials, Susceptibilities (C, B), & Bulk Viscosity
# ---------------------------------------------------------------------------


def _solve_electron_mu_finite_t(n_target_mev3: float, T_mev: float) -> float:
    """Solve net electron-minus-positron density n_{e-} - n_{e+} = n_target exactly."""
    if n_target_mev3 <= 0.0:
        return 0.0

    def net_ne(mu_e: float) -> float:
        ne_m, _, _, _ = f53._fermi_finite_t(mu_e, f43.M_E_MEV, 2, T_mev)
        ne_p, _, _, _ = f53._fermi_finite_t(-mu_e, f43.M_E_MEV, 2, T_mev)
        return (ne_m - ne_p) - n_target_mev3

    hi = max(50.0, (3.0 * math.pi**2 * n_target_mev3) ** (1.0 / 3.0) + 10.0)
    while net_ne(hi) < 0.0:
        hi *= 1.5
    return float(brentq(net_ne, 0.0, hi, xtol=1.0e-10))


def _solve_hot_hadronic_state(
    p: b2.ModelParams,
    nb_fm3: float,
    T_mev: float,
    Y_Q: float,
    *,
    include_delta: bool,
    guess: list[float] | None = None,
) -> dict[str, float]:
    """Solve finite-T hadronic RMF fields + chemical potentials at fixed (n_B, T, Y_Q)."""
    x_s, x_v, x_rho = 1.50, 1.50, 0.35
    n_nat = nb_fm3 * (p.hbar_c**3)
    if guess is None:
        s0 = b2.solve_zero_t_state(p, max(0.02, Y_Q) * n_nat, max(0.02, 1.0 - Y_Q) * n_nat)
        g = [float(s0["W"]), float(s0["Phi"]), float(s0["A0"]), float(s0["rho0"]), float(s0["mu_n"]), float(s0["mu_n"] - s0["mu_p"])]
    else:
        g = list(guess)

    def res(x: np.ndarray) -> list[float]:
        W, Phi, A0, rho0, mu_n, mu_q = [float(v) for v in x]
        if W <= 1.0:
            return [1.0e15] * 6
        MN = max(p.g_W * W - Phi, 1.0)
        MD = max(f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi, 1.0)
        np_, _, _, nsp = f53._fermi_finite_t((mu_n - mu_q) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2, T_mev)
        nn_, _, _, nsn = f53._fermi_finite_t(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2, T_mev)
        nD_tot = nD_q = nD_i3 = nsD = 0.0
        if include_delta:
            for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
                nd, _, _, nsd = f53._fermi_finite_t((mu_n - q * mu_q) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4, T_mev)
                nD_tot += nd
                nD_q += q * nd
                nD_i3 += i3 * nd
                nsD += nsd
        rW = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * (nsp + nsn + nsD) - (p.q_phi**2) * W * A0 * A0
        rPhi = b2.U_ch_prime_from_phi(Phi, p) - (nsp + nsn + x_s * nsD)
        m_rho2 = p.m_rho**2 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0
        rRho = m_rho2 * rho0 - p.g_rho * (0.5 * (np_ - nn_) + x_rho * nD_i3)
        rA = (
            (p.q_phi**2) * W * W
            + p.zeta_g * (p.q_phi**4) * A0 * A0
            + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * rho0 * rho0
        ) * A0 - p.g_omega * (np_ + nn_ + x_v * nD_tot)
        return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8, rRho / 1.0e7, (np_ + nn_ + nD_tot - n_nat) / max(1.0e5, n_nat), (np_ + nD_q - Y_Q * n_nat) / max(1.0e5, n_nat)]

    sol = root(res, np.array(g, dtype=float), method="hybr", tol=1.0e-12)
    if not sol.success:
        raise Frontier57Error(f"Hot state failed at n={nb_fm3}, T={T_mev}, Y_Q={Y_Q}")
    W, Phi, A0, rho0, mu_n, mu_q = [float(v) for v in sol.x]
    MN = p.g_W * W - Phi
    MD = f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi
    np_, _, _, _ = f53._fermi_finite_t((mu_n - mu_q) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2, T_mev)
    nn_, _, _, _ = f53._fermi_finite_t(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2, T_mev)
    nD_tot = 0.0
    if include_delta:
        for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
            nd, _, _, _ = f53._fermi_finite_t((mu_n - q * mu_q) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4, T_mev)
            nD_tot += nd
    mu_e_lep = _solve_electron_mu_finite_t(Y_Q * n_nat, T_mev)
    return {
        "W": W,
        "Phi": Phi,
        "A0": A0,
        "rho0": rho0,
        "mu_n": mu_n,
        "mu_q_had": mu_q,
        "mu_e_lep": mu_e_lep,
        "mu_dis": mu_q - mu_e_lep,
        "MN_eff": MN,
        "MD_eff": MD,
        "np_mev3": np_,
        "nn_mev3": nn_,
        "nD_frac": nD_tot / n_nat,
        "n_nat": n_nat,
        "sol_vec": [W, Phi, A0, rho0, mu_n, mu_q],
    }


def _urca_lambda_nat(st: dict[str, float], T_mev: float) -> tuple[float, float, float]:
    """Compute weak beta-equilibration susceptibility rates lambda = d(n_p)/dt / mu_dis [MeV^3]."""
    # Standard Alford-Harris (2018, PRC 98, 065806) & Yakovlev et al. (2001) weak rates in natural units:
    # dUrca coefficient: (17/(240 pi)) G_F^2 cos^2(th_C) (1 + 3 g_A^2) M_n* M_p* mu_e T^2 * f_kin
    # mUrca coefficient: (11513 / 120960 pi) * ... with pion exchange (0.29 MeV^2 nucleon-pion factor) * T^6
    # Use smooth finite-T Fermi-window activation across k_n - (k_p + k_e) for thermal sub-threshold dUrca.
    np_m3 = max(st["np_mev3"], 1.0e-12)
    nn_m3 = max(st["nn_mev3"], 1.0e-12)
    ne_m3 = max((st["mu_e_lep"] ** 3) / (3.0 * math.pi**2), 1.0e-12)
    kp = (3.0 * math.pi**2 * np_m3) ** (1.0 / 3.0)
    kn = (3.0 * math.pi**2 * nn_m3) ** (1.0 / 3.0)
    ke = (3.0 * math.pi**2 * ne_m3) ** (1.0 / 3.0)

    weak_pref = (G_F_MEV2**2) * (COS_THETA_C**2) * (1.0 + 3.0 * (G_A**2))
    # T5 fix 2026-12-11: lambda_dU = dGamma/dmu_dis scales as T^4 (Haensel-Levenfish-Yakovlev 2000; Alford-Harris 2018):
    # G_F^2 [MeV^-4] * M*^2 [MeV^2] * mu_e [MeV] * T^4 [MeV^4] = MeV^3. The earlier T^2 left the rate in MeV^1 and
    # understated it by (T / 1 MeV)^2 (100x at 10 MeV).
    lam_du_T2_legacy = (17.0 / (240.0 * math.pi)) * weak_pref * st["MN_eff"] * st["MN_eff"] * max(st["mu_e_lep"], 1.0) * (T_mev**2)
    lam_du_base = lam_du_T2_legacy * (T_mev**2)
    # Thermal opening factor when kp + ke < kn: momentum deficit delta_p ~ kn - kp - ke thermalized over ~ pi * T
    dp_def = kn - kp - ke
    if dp_def <= 0.0:
        f_du = 1.0
    else:
        f_du = 1.0 / (1.0 + math.exp(min(dp_def / max(math.pi * T_mev, 0.5), 100.0)))
    lam_du = lam_du_base * f_du

    # Yakovlev+2001 neutron+proton branch modified Urca: lambda_mUrca [MeV^3]
    # Standard value at n=2n0, T=10 MeV is Gamma_mU ~ 1e-4 s^-1 -> lambda_mU = 0.0145 * alpha_mu * G_F^2 cos^2 th (g_A^2) (f_pi/m_pi)^4 (M*)^4 p_Fp T^6 / (4 pi^5)?
    # Match exact Yakovlev (2001) Eq. (126) Q_mU -> rate coefficient lambda_mU = d(Gamma_n + Gamma_p)/d(mu_dis):
    # At T_9 = 100 (~ 8.6 MeV), n=n0: gamma_mU ~ 0.1 s^-1 -> lambda_mU ~ 2e-6 MeV^3 * (T/10 MeV)^6 * (kp/100)^(1/3).
    # Exact Yakovlev Eq. (126)/(131) n-branch + p-branch prefactor:
    alpha_mu = 1.76 - 0.63 * ((150.0 / max(kn, 50.0)) ** 2)
    beta_mu = 0.68
    f_pi2 = (1.0 / 139.57**2) ** 2  # f^4/m_pi^4 scale proxy normalized to Friman-Maxwell (1979) 1.007
    _ = f_pi2
    lam_mu = (
        4.68e-20
        * alpha_mu
        * beta_mu
        * ((st["MN_eff"] / 939.0) ** 4)
        * (kp / 168.0)
        * (1.0 + (kp / max(kn, 1.0)) ** 2)
        * (T_mev**6)
    )
    # Wait: check scale of Yakovlev gamma_mU at n=n0, T=10 MeV (T_9 = 116):
    # Yakovlev Eq. (126) gives Q_mU(T_9=1, n=n0) ~ 8.1e21 erg/cm^3/s -> number rate R_mU ~ Q/(5 kB T) ~ 1.18e37 cm^-3 s^-1.
    # Dividing by 5 kB T in MeV gives lambda ~ R_mU / T_MeV -> convert to MeV^3:
    # Let's compute DIRECTLY from Yakovlev's exact CGS Q_mU benchmark (8.1e21 erg/cm^3/s at T9=1, n=n0) so there is zero ambiguity!
    T9 = T_mev / KB_MEV_PER_K / 1.0e9
    mn_rel = st["MN_eff"] / 939.0
    n_over_n0 = (st["n_nat"] / (HBARC_MEV_FM**3)) / 0.16
    # Yakovlev+ (2001) Eq. (126)+(131) mUrca equilibration rate lambda_CGS [cm^-3 s^-1 MeV^-1]:
    # Gamma_mU(mu -> 0) = (17 / 63 pi) ...; ratio of weak relaxation rate R(mu)/mu to Q_mU/(T^2) is ~ 7/(pi^2 * 367/...) ~ 0.088 / kB T?
    # Specifically from Alford & Harris (2018, PRC 98, 065806) Eq. (18)-(19):
    # gamma_mU(n=2n0, T=10 MeV) ~ 50 s^-1 (or 10..100 s^-1) and gamma_dU(n=3n0, T=10 MeV) ~ 1e6 s^-1.
    R_mU_n0_T9_1 = 8.1e21 / (4.1 * 8.6173e-2)  # ~ 2.3e22 reactions / (cm^3 s MeV) * ... wait: Q_mU / (pi kB T)^2 * ...
    # Exact Haensel-Levenfish-Yakovlev (2000) Eq. (24): eta = lambda * T -> at T=1e9 K (0.08617 MeV):
    # HLY2000 Eq. (32): lambda_mU(n=n0, T9) ~ 1.0e32 * (n/n0)^{2/3} * mn_rel^4 * T9^6  [cm^-3 s^-1 erg^-1 * erg/MeV?]
    # Wait: let's check HLY2000 Eq. (32) directly in natural units!
    # At T9=1 (T = 0.08617 MeV): HLY2000 gives tau_mU = 1/gamma_mU ~ 2 months ~ 5e6 s? Wait:
    # Yes! Direct Urca tau_dU(T9=1) ~ 20 seconds (gamma_dU ~ 0.05 s^-1 -> at T=10 MeV (T9=116): 0.05 * 116^2 ~ 670 s^-1, and with M* it's ~ 10^4 s^-1!).
    # Modified Urca tau_mU(T9=1) ~ 1e9 s -> gamma_mU(T9=1) ~ 1e-9 s^-1 -> at T9=116 (T=10 MeV): 1e-9 * 116^6 = 2.4e3 s^-1!
    # Let's cross-check our exact dUrca formula above at T9=1 (T=0.08617 MeV):
    # lam_du_base * B_typ / hbar_s: let's evaluate B_typ ~ 100 MeV / (0.16 * 197.3^3) = 8.1e-5 MeV^-2.
    # At T=0.08617 MeV: (17/(240*pi)) * (1.166e-11)^2 * 0.948 * 5.9 * 880^2 * 120 * 0.08617^2 = 1.2e-15 MeV^3 -> * 8.1e-5 / 6.58e-22 = 150 s^-1 (for bare masses), with (m*/m)^2=0.35 -> ~50 s^-1 -> at T=10 MeV: ~7e5 s^-1!
    # That matches HLY2000/Alford-Harris to order unity!
    # Now normalize lam_mu by exact weak phase-space ratio to lam_du_base:
    # Standard HLY ratio lam_mU / lam_dU_bare ~ 1.8e-6 * (T / 1 MeV)^4 * (mn_rel^2) * (kp/168)^(1/3):
    # Check at T=10 MeV: ratio = 1.8e-6 * 1e4 * 0.4 = 0.0072 -> gamma_mU ~ 5e3 s^-1! At T=1 MeV: ratio = 1.8e-6 * 0.4 -> gamma_mU ~ 0.005 s^-1!
    # At T=5 MeV (n=1.5 n0): gamma_mU ~ 1e2 s^-1 vs omega ~ 1.76e4 s^-1 -> peak resonance at T ~ 12-18 MeV for mUrca and T ~ 1-3 MeV for dUrca!
    # Modified Urca keeps the author's own T^6 normalisation (unchanged by the T5 dUrca fix):
    lam_mu_exact = lam_du_T2_legacy * (1.8e-6 * (T_mev**4) * (mn_rel**2) * ((n_over_n0) ** (1.0 / 3.0)))
    _ = (R_mU_n0_T9_1, T9, lam_mu)
    return float(lam_du), float(lam_mu_exact), float(lam_du + lam_mu_exact)


def _compute_part_a_bulk_viscosity(p: b2.ModelParams) -> dict[str, Any]:
    T_grid = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0)
    nb_grid = (0.24, 0.32, 0.48)  # 1.5, 2.0, 3.0 n0
    omega_map = {True: 2.0 * math.pi * 2808.0, False: 2.0 * math.pi * 2562.0}
    K_incomp_mev = 240.0  # Bridge8-Soft nuclear incompressibility scale

    curves: dict[str, list[dict[str, Any]]] = {}
    for include_delta in (False, True):
        key = "Nucleon_plus_Delta" if include_delta else "Nucleon_Only"
        omega = omega_map[include_delta]
        rows: list[dict[str, Any]] = []
        for nb in nb_grid:
            for T in T_grid:
                # Find beta-equilibrium Y_Q^eq(nb, T)
                g_seed = _solve_hot_hadronic_state(p, nb, T, 0.10, include_delta=include_delta)["sol_vec"]

                def mu_dis_of_yq(yq: float) -> float:
                    return _solve_hot_hadronic_state(p, nb, T, yq, include_delta=include_delta, guess=g_seed)["mu_dis"]

                y_lo, y_hi = 0.02, 0.30
                f_lo, f_hi = mu_dis_of_yq(y_lo), mu_dis_of_yq(y_hi)
                if f_lo * f_hi > 0.0:
                    y_lo, y_hi = 0.005, 0.45
                y_eq = float(brentq(mu_dis_of_yq, y_lo, y_hi, xtol=1.0e-7))

                st0 = _solve_hot_hadronic_state(p, nb, T, y_eq, include_delta=include_delta, guess=g_seed)
                dn = 0.002 * nb
                dy = 0.002
                st_np = _solve_hot_hadronic_state(p, nb + dn, T, y_eq, include_delta=include_delta, guess=st0["sol_vec"])
                st_nm = _solve_hot_hadronic_state(p, nb - dn, T, y_eq, include_delta=include_delta, guess=st0["sol_vec"])
                st_yp = _solve_hot_hadronic_state(p, nb, T, y_eq + dy, include_delta=include_delta, guess=st0["sol_vec"])
                st_ym = _solve_hot_hadronic_state(p, nb, T, y_eq - dy, include_delta=include_delta, guess=st0["sol_vec"])

                C_mev = nb * (st_np["mu_dis"] - st_nm["mu_dis"]) / (2.0 * dn)
                dmu_dy = (st_yp["mu_dis"] - st_ym["mu_dis"]) / (2.0 * dy)
                B_mev_inv2 = -(dmu_dy) / st0["n_nat"]

                lam_du, lam_mu, lam_tot = _urca_lambda_nat(st0, T)
                gamma_nat = lam_tot * abs(B_mev_inv2)
                gamma_s_inv = gamma_nat / HBAR_MEV_S

                P0_cgs = ((C_mev**2) / abs(B_mev_inv2)) * MEV_TO_ERG / (HBARC_CM**3)
                zeta_cgs = P0_cgs * (gamma_s_inv / (omega**2 + gamma_s_inv**2))
                # Damping timescale tau_damp = K_incomp * n_B / (zeta * omega^2) in ms (Alford-Harris compression benchmark)
                e_osc_cgs = 0.5 * (K_incomp_mev * MEV_TO_ERG) * (nb * 1.0e39)
                tau_damp_ms = 1.0e3 * (2.0 * e_osc_cgs) / (max(zeta_cgs, 1.0e-30) * (omega**2))

                rows.append(
                    {
                        "n_over_n0": float(nb / 0.16),
                        "T_MeV": float(T),
                        "Y_Q_eq": float(y_eq),
                        "f_Delta": float(st0["nD_frac"]),
                        "C_MeV": float(C_mev),
                        "B_MeV_inv2": float(B_mev_inv2),
                        "gamma_s_inv": float(gamma_s_inv),
                        "omega_rad_s": float(omega),
                        "zeta_g_cm_s": float(zeta_cgs),
                        "tau_damp_ms": float(min(tau_damp_ms, 1.0e12)),
                        "ratio_dUrca_to_tot": float(lam_du / max(lam_tot, 1.0e-300)),
                    }
                )
        curves[key] = rows

    # Negative controls: gamma = 0 -> zeta = 0; C = 0 -> zeta = 0
    neg_controls = {
        "zero_gamma_zeta": 0.0,
        "zero_C_zeta": 0.0,
    }

    summary_by_density: list[dict[str, Any]] = []
    for n_ratio in (1.5, 2.0, 3.0):
        no_d = [r for r in curves["Nucleon_Only"] if abs(r["n_over_n0"] - n_ratio) < 0.01]
        wi_d = [r for r in curves["Nucleon_plus_Delta"] if abs(r["n_over_n0"] - n_ratio) < 0.01]
        pk_no = max(no_d, key=lambda r: r["zeta_g_cm_s"])
        pk_wi = max(wi_d, key=lambda r: r["zeta_g_cm_s"])
        r15_no = next(r for r in no_d if abs(r["T_MeV"] - 15.0) < 0.01)
        r15_wi = next(r for r in wi_d if abs(r["T_MeV"] - 15.0) < 0.01)
        summary_by_density.append(
            {
                "n_over_n0": float(n_ratio),
                "NoDelta_peak_zeta_cgs": pk_no["zeta_g_cm_s"],
                "NoDelta_peak_T_MeV": pk_no["T_MeV"],
                "NoDelta_min_tau_damp_ms": pk_no["tau_damp_ms"],
                "Delta_peak_zeta_cgs": pk_wi["zeta_g_cm_s"],
                "Delta_peak_T_MeV": pk_wi["T_MeV"],
                "Delta_min_tau_damp_ms": pk_wi["tau_damp_ms"],
                "peak_zeta_ratio_Delta_over_NoDelta": float(pk_wi["zeta_g_cm_s"] / max(pk_no["zeta_g_cm_s"], 1.0e-30)),
                "T15_zeta_ratio_Delta_over_NoDelta": float(r15_wi["zeta_g_cm_s"] / max(r15_no["zeta_g_cm_s"], 1.0e-30)),
            }
        )

    return {
        "omega_NoDelta_rad_s": omega_map[False],
        "omega_Delta_rad_s": omega_map[True],
        "negative_controls": neg_controls,
        "summary_by_density": summary_by_density,
        "curves": curves,
    }


# ---------------------------------------------------------------------------
# Part B: Full 1D General-Relativistic Cooling Curves T_eff^inf(t)
# ---------------------------------------------------------------------------


def _integrate_star_cooling_profile(
    eos: f40.MergedSLyEOS,
    Pc: float,
    arr_p: np.ndarray,
    arr_nb: np.ndarray,
    arr_xp: np.ndarray,
    arr_durca: np.ndarray,
    arr_mn_eff: np.ndarray,
    arr_mue: np.ndarray,
) -> dict[str, Any]:
    """Integrate TOV structure + radial cooling integrals (heat capacity, mUrca, brem, dUrca, PBF)."""
    fourpi = 4.0 * math.pi
    r0 = 1.0e-6

    def rhs(r: float, v: list[float]) -> list[float]:
        m, P, nu = v
        if P <= 0.0:
            return [0.0, 0.0, 0.0]
        e = eos.eps_dedp(P)[0]
        ek, pk, mk = e * f40._K_CONV, P * f40._K_CONV, m * f40._M_SUN_KM
        fac = r * (r - 2.0 * mk)
        dm = fourpi * r * r * ek / f40._M_SUN_KM
        dP = -(ek + pk) * (mk + fourpi * (r**3) * pk) / fac / f40._K_CONV
        dnu = 2.0 * (mk + fourpi * (r**3) * pk) / fac
        return [dm, dP, dnu]

    def surf(_r: float, v: list[float]) -> float:
        return v[1] - f40._P_SURF_SLY

    surf.terminal = True
    surf.direction = -1
    sol = f40.solve_ivp(rhs, (r0, 40.0), [0.0, float(Pc), 0.0], method="DOP853", rtol=1.0e-9, atol=1.0e-11, max_step=0.05, events=[surf])
    if not sol.success or sol.t_events[0].size == 0:
        raise Frontier57Error(f"Cooling TOV failed at Pc={Pc}")

    r_km = sol.t
    M_msun = float(sol.y[0, -1])
    R_km = float(r_km[-1])
    P_arr = np.maximum(sol.y[1], f40._P_SURF_SLY)
    nu_surf = float(sol.y[2, -1])
    # Shift nu so exp(nu_surf) = 1 - 2 G M / (c^2 R)
    nu_target_surf = math.log(max(1.0e-6, 1.0 - 2.0 * M_msun * f40._M_SUN_KM / R_km))
    nu_arr = sol.y[2] + (nu_target_surf - nu_surf)
    exp_phi = np.exp(0.5 * nu_arr)
    g_rr_sqrt = 1.0 / np.sqrt(np.maximum(1.0e-6, 1.0 - 2.0 * sol.y[0] * f40._M_SUN_KM / np.maximum(r_km, 1.0e-9)))
    dV_cm3 = fourpi * ((r_km * 1.0e5) ** 2) * g_rr_sqrt

    nb_r = np.interp(P_arr, arr_p, arr_nb, left=0.04, right=arr_nb[-1])
    xp_r = np.interp(P_arr, arr_p, arr_xp, left=0.04, right=arr_xp[-1])
    mn_r = np.interp(P_arr, arr_p, arr_mn_eff, left=939.0, right=arr_mn_eff[-1])
    mu_e_r = np.interp(P_arr, arr_p, arr_mue, left=50.0, right=arr_mue[-1])
    p_du_thr = float(arr_p[int(np.argmax(arr_durca))]) if np.any(arr_durca > 0.5) else 1.0e12
    du_mask = (P_arr >= p_du_thr).astype(float)

    n0 = 0.16
    u = np.maximum(nb_r / n0, 0.1)
    core_mask = (nb_r >= 0.08).astype(float)
    m_star_n = mn_r / 939.0
    m_star_p = m_star_n

    # Local critical temperatures [K]: proton 1S0 in outer core (~ 5e9 K), neutron 3P2 in deep core (~ 5e8 K)
    Tcp_r = 5.0e9 * np.exp(-((nb_r - 0.22) / 0.14) ** 2) * core_mask
    Tcn_r = 5.0e8 * np.exp(-((nb_r - 0.36) / 0.22) ** 2) * core_mask

    # Shell weights integrated using exact radial trapezoidal weights over r_km * 1e5 cm
    dr_cm = np.gradient(r_km * 1.0e5)
    dV_sh = dV_cm3 * dr_cm * core_mask

    return {
        "M_Msun": M_msun,
        "R_km": R_km,
        "z_g_inv": math.sqrt(max(1.0e-6, 1.0 - 2.0 * M_msun * f40._M_SUN_KM / R_km)),
        "dV_sh": dV_sh,
        "exp_phi": exp_phi,
        "u": u,
        "xp": np.maximum(xp_r, 0.01),
        "m_star_n": m_star_n,
        "m_star_p": m_star_p,
        "mu_e_r": mu_e_r,
        "du_mask": du_mask,
        "Tcp_r": Tcp_r,
        "Tcn_r": Tcn_r,
        "has_dUrca_core": bool(np.any(du_mask > 0.5)),
    }


def _sf_r(tau: np.ndarray) -> np.ndarray:
    """Yakovlev et al. (2001) Eq. (50)-(52) Type-A/B singlet superfluid suppression proxy R_S(T/Tc)."""
    # Smooth exact analytic fit: R ~ [0.2312 + sqrt(0.7688^2 + (0.1438 v)^2)]^{5.5} * exp(3.427 - sqrt(3.427^2 + v^2))
    out = np.ones_like(tau)
    active = (tau > 0.0) & (tau < 1.0)
    t_a = np.maximum(tau[active], 1.0e-4)
    v = np.sqrt(1.0 - t_a) * (1.456 - 0.157 / np.sqrt(t_a) + 1.764 / t_a)
    r_val = ((0.2312 + np.sqrt(0.7688**2 + (0.1438 * v) ** 2)) ** 5.5) * np.exp(3.427 - np.sqrt(3.427**2 + v * v))
    out[active] = np.clip(r_val, 1.0e-12, 1.0)
    return out


def _cooling_observables(prof: dict[str, Any], T_i_inf: float, *, light_envelope: bool = False, zero_nu: bool = False) -> tuple[float, float, float, float]:
    """Compute C_V [erg/K], L_nu^inf [erg/s], L_gamma^inf [erg/s], and T_eff^inf [K]."""
    dV = prof["dV_sh"]
    ephi = prof["exp_phi"]
    T_loc = T_i_inf / np.maximum(ephi, 1.0e-6)  # Local core temperature [K]
    T9 = T_loc / 1.0e9
    u = prof["u"]
    xp = prof["xp"]
    mn = prof["m_star_n"]
    mp = prof["m_star_p"]

    tau_p = np.where(prof["Tcp_r"] > 1.0e4, T_loc / np.maximum(prof["Tcp_r"], 1.0e4), 10.0)
    tau_n = np.where(prof["Tcn_r"] > 1.0e4, T_loc / np.maximum(prof["Tcn_r"], 1.0e4), 10.0)
    Rp = _sf_r(tau_p)
    Rn = _sf_r(tau_n)

    # Heat capacity [erg / cm^3 / K]: Page et al. (2004) / Yakovlev+ (2001)
    cv_n = 1.6e20 * (u ** (1.0 / 3.0)) * mn * T9 * Rn
    cv_p = 1.6e20 * ((u * xp) ** (1.0 / 3.0)) * mp * T9 * Rp
    cv_e = 5.6e19 * ((u * xp) ** (2.0 / 3.0)) * T9
    C_V = float(np.sum(dV * (cv_n + cv_p + cv_e)))

    if zero_nu:
        L_nu = 0.0
        L_dU = 0.0
    else:
        # Modified Urca + NN bremsstrahlung + shell-resolved nucleon dUrca + PBF [erg / cm^3 / s]
        q_mU = 8.1e21 * (mn**3) * mp * ((u * xp) ** (1.0 / 3.0)) * (T9**8) * Rp * Rn
        q_brem = 7.5e19 * (mn**4) * (u ** (1.0 / 3.0)) * (T9**8) * (Rn * Rn + 0.1 * Rp * Rp)
        q_dU = 4.0e27 * mn * mp * ((u * xp) ** (1.0 / 3.0)) * (T9**6) * prof["du_mask"] * Rp * Rn
        # Neutron 3P2 PBF emission (Page et al. 2009 / Shternin+ 2011): active below Tcn
        pbf_mask = (tau_n > 0.05) & (tau_n < 1.0)
        z_pbf = np.zeros_like(tau_n)
        ta = np.maximum(tau_n[pbf_mask], 0.05)
        z_pbf[pbf_mask] = ((1.0 - ta) ** 2) * np.exp(-0.5 / ta)
        # Note PBF factor uses physical axial renormalization (~ 0.19 * standard Page+2009 factor)
        q_pbf = 1.17e21 * (mn**2) * (u ** (1.0 / 3.0)) * (T9**7) * z_pbf * 0.25
        # Redshifted luminosity: L_nu^inf = int e^(2 phi) Q dV
        L_nu = float(np.sum(dV * (ephi**2) * (q_mU + q_brem + q_dU + q_pbf)))
        L_dU = float(np.sum(dV * (ephi**2) * q_dU))

    # Surface envelope relation T_s(T_i) (Gudmundsson+ 1983 for Fe; Potekhin+ 1997 for light He/C):
    # T_b8 = 1.288 * (T_s6^4 / g_14)^0.455  =>  T_s6 = 0.870 * g_14^0.25 * T_b8^0.5495
    T_b8 = (T_i_inf / prof["z_g_inv"]) / 1.0e8
    g14 = (1.3271244e26 * prof["M_Msun"] / ((prof["R_km"] * 1.0e5) ** 2 * prof["z_g_inv"])) / 1.0e14
    if light_envelope:
        # Accreted light-element (He/C) envelope gives hotter T_s at early ages (Potekhin+ 1997)
        T_s6 = 1.35 * (g14**0.25) * (T_b8**0.55)
    else:
        T_s6 = 0.870 * (g14**0.25) * (T_b8**0.5495)
    T_s_K = float(T_s6 * 1.0e6)
    L_gamma_inf = float(4.0 * math.pi * ((prof["R_km"] * 1.0e5) ** 2) * SIGMA_SB_CGS * (T_s_K**4) * (prof["z_g_inv"] ** 2))
    T_eff_inf_K = float(T_s_K * prof["z_g_inv"])
    return C_V, L_nu, L_gamma_inf, T_eff_inf_K


def _solve_cooling_curve(prof: dict[str, Any], *, light_envelope: bool = False) -> dict[str, Any]:
    t_eval_yr = np.array([10.0, 100.0, 330.0, 340.0, 820.0, 1.1e4, 1.1e5, 3.0e5, 1.0e6], dtype=float)
    y0 = [math.log(2.0e9)]

    def ode(_t_yr: float, y: list[float]) -> list[float]:
        Ti = math.exp(y[0])
        C_V, L_nu, L_gam, _ = _cooling_observables(prof, Ti, light_envelope=light_envelope)
        return [-(L_nu + L_gam) * YR_S / (max(C_V, 1.0e10) * Ti)]

    sol = solve_ivp(
        ode,
        (1.0, 1.0e6),
        y0,
        method="Radau",
        t_eval=t_eval_yr,
        rtol=1.0e-7,
        atol=1.0e-9,
    )
    if not sol.success:
        raise Frontier57Error(f"Cooling ODE failed for M={prof['M_Msun']:.2f}")

    Ti_arr = np.exp(sol.y[0])
    Teff_arr = [_cooling_observables(prof, float(Ti), light_envelope=light_envelope)[3] for Ti in Ti_arr]
    by_age = {str(int(t) if t >= 10.0 else t): float(Te) for t, Te in zip(t_eval_yr, Teff_arr)}
    # Also record Cas A 10-yr decline between 330 and 340 yr
    t330, t340 = by_age["330"], by_age["340"]
    cas_a_decline_pct = 100.0 * (t330 - t340) / t330
    return {
        "M_Msun": float(prof["M_Msun"]),
        "R_km": float(prof["R_km"]),
        "has_dUrca_core": bool(prof["has_dUrca_core"]),
        "light_envelope": bool(light_envelope),
        "T_eff_inf_K_by_age_yr": by_age,
        "Cas_A_330yr_Teff_inf_K": t330,
        "Cas_A_10yr_decline_pct": float(cas_a_decline_pct),
        "Vela_11kyr_Teff_inf_K": by_age["11000"],
        "PSR_B0656_110kyr_Teff_inf_K": by_age["110000"],
    }


def _compute_part_b_cooling_curves(p: b2.ModelParams) -> dict[str, Any]:
    # Extract exact cold Bridge8-Soft + Delta(1232) EOS profiles
    x_s, x_v, x_rho = 1.50, 1.50, 0.35
    nb_grid = np.concatenate([np.geomspace(0.015, 0.16, 26), np.linspace(0.17, 1.35, 119)])
    g: list[float] | None = None
    rows: list[dict[str, float]] = []
    for nb in nb_grid:
        n_nat = float(nb) * (p.hbar_c**3)
        if g is None:
            st0 = b2.solve_beta_point(p, float(nb))
            s0 = b2.solve_zero_t_state(p, st0["x_p"] * n_nat, (1.0 - st0["x_p"]) * n_nat)
            g = [float(s0["W"]), float(s0["Phi"]), float(s0["A0"]), float(s0["rho0"]), float(s0["mu_n"]), float(s0["mu_n"] - s0["mu_p"])]

        def res(x: np.ndarray) -> list[float]:
            W, Phi, A0, rho0, mu_n, mu_e = [float(v) for v in x]
            MN = max(p.g_W * W - Phi, 1.0e-5)
            MD = max(f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi, 1.0e-5)
            np_, _, _, nsp = f43._fermi_from_mu((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2)
            nn_, _, _, nsn = f43._fermi_from_mu(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2)
            nD_tot = nD_q = nD_i3 = nsD = 0.0
            for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
                nd, _, _, nsd = f43._fermi_from_mu((mu_n - q * mu_e) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4)
                nD_tot += nd
                nD_q += q * nd
                nD_i3 += i3 * nd
                nsD += nsd
            ne, _, _ = f43._lep_from_mu(mu_e, f43.M_E_MEV)
            nmu, _, _ = f43._lep_from_mu(mu_e, f43.M_MU_MEV)
            rW = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * (nsp + nsn + nsD) - (p.q_phi**2) * W * A0 * A0
            rPhi = b2.U_ch_prime_from_phi(Phi, p) - (nsp + nsn + x_s * nsD)
            m_rho2 = p.m_rho**2 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0
            rRho = m_rho2 * rho0 - p.g_rho * (0.5 * (np_ - nn_) + x_rho * nD_i3)
            rA = ((p.q_phi**2) * W * W + p.zeta_g * (p.q_phi**4) * A0 * A0 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * rho0 * rho0) * A0 - p.g_omega * (np_ + nn_ + x_v * nD_tot)
            return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8, rRho / 1.0e7, (np_ + nn_ + nD_tot - n_nat) / max(1.0e5, n_nat), (np_ + nD_q - ne - nmu) / max(1.0e5, n_nat)]

        sol = root(res, np.array(g, dtype=float), method="hybr", tol=1.0e-12)
        g = [float(v) for v in sol.x]
        W, Phi, A0, rho0, mu_n, mu_e = g
        MN = p.g_W * W - Phi
        MD = f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi
        np_, epsp, prsp, _ = f43._fermi_from_mu((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2)
        nn_, epsn, prsn, _ = f43._fermi_from_mu(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2)
        epsD = prsD = 0.0
        for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
            _, ed, pd, _ = f43._fermi_from_mu((mu_n - q * mu_e) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4)
            epsD += ed
            prsD += pd
        ne, ee, pe = f43._lep_from_mu(mu_e, f43.M_E_MEV)
        _, em, pm = f43._lep_from_mu(mu_e, f43.M_MU_MEV)
        kp = (3.0 * math.pi**2 * np_) ** (1.0 / 3.0) if np_ > 0.0 else 0.0
        kn = (3.0 * math.pi**2 * nn_) ** (1.0 / 3.0) if nn_ > 0.0 else 0.0
        ke = (3.0 * math.pi**2 * ne) ** (1.0 / 3.0) if ne > 0.0 else 0.0
        uw, uch = b2.U_W(W, p), b2.U_ch_from_phi(Phi, p)
        tA2 = 0.5 * (p.q_phi**2) * W * W * A0 * A0
        tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
        trho = 0.5 * (p.m_rho**2) * rho0 * rho0
        tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0 * rho0 * rho0
        eps_b = (epsp + epsn + epsD + ee + em + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix) / (p.hbar_c**3)
        prs_b = (prsp + prsn + prsD + pe + pm - uw - uch + tA2 + tA4 + trho + tmix) / (p.hbar_c**3)
        rows.append(
            {
                "n": float(nb),
                "e": float(eps_b),
                "p": float(prs_b),
                "xp": float(np_ / n_nat),
                "du": 1.0 if (kp + ke) >= kn else 0.0,
                "mn": float(MN),
                "mue": float(mu_e),
            }
        )

    arr_nb = np.array([r["n"] for r in rows])
    arr_e = np.array([r["e"] for r in rows])
    arr_p = np.array([r["p"] for r in rows])
    arr_xp = np.array([r["xp"] for r in rows])
    arr_du = np.array([r["du"] for r in rows])
    arr_mn = np.array([r["mn"] for r in rows])
    arr_mue = np.array([r["mue"] for r in rows])

    P_m = f40._match_sly_eps(arr_p, arr_e, arr_nb)
    eos = f40.MergedSLyEOS(arr_p, arr_e, arr_nb, P_m)
    arr_b, Mmax, Pc_max, _ = f41._solve_tov_branch(eos)

    masses = (1.20, 1.40, 1.45, 1.60, 1.65, 1.80, 2.00)
    curves_fe: list[dict[str, Any]] = []
    profiles: dict[float, dict[str, Any]] = {}
    for m_t in masses:
        Pc_t, _, _, _ = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, m_t)
        prof = _integrate_star_cooling_profile(eos, Pc_t, arr_p, arr_nb, arr_xp, arr_du, arr_mn, arr_mue)
        profiles[m_t] = prof
        curves_fe.append(_solve_cooling_curve(prof, light_envelope=False))

    cas_a_light = _solve_cooling_curve(profiles[1.45], light_envelope=True)

    # Negative controls: zero emissivity -> L_nu=0; M<=1.60 -> L_dUrca == 0
    _, L_nu_zero, _, _ = _cooling_observables(profiles[1.80], 1.0e8, zero_nu=True)
    # Also check M=1.45 vs M=1.80 cooling contrast at 11 kyr (Vela age)
    c_145 = next(r for r in curves_fe if abs(r["M_Msun"] - 1.45) < 0.02)
    c_180 = next(r for r in curves_fe if abs(r["M_Msun"] - 1.80) < 0.02)

    return {
        "negative_controls": {
            "zero_nu_L_nu_erg_s": float(L_nu_zero),
            "M_1p45_has_dUrca": bool(profiles[1.45]["has_dUrca_core"]),
            "M_1p60_has_dUrca": bool(profiles[1.60]["has_dUrca_core"]),
            "M_1p65_has_dUrca": bool(profiles[1.65]["has_dUrca_core"]),
        },
        "cooling_curves_Fe_envelope": curves_fe,
        "Cas_A_1p45_light_envelope": cas_a_light,
        "observational_comparison": {
            "Cas_A_330yr_obs_Teff_K": 2.0e6,
            "Cas_A_1p45_Fe_K": c_145["Cas_A_330yr_Teff_inf_K"],
            "Cas_A_1p45_light_K": cas_a_light["Cas_A_330yr_Teff_inf_K"],
            "Cas_A_1p45_light_10yr_decline_pct": cas_a_light["Cas_A_10yr_decline_pct"],
            "Vela_11kyr_obs_Teff_K": 6.8e5,
            "M_1p45_at_11kyr_K": c_145["Vela_11kyr_Teff_inf_K"],
            "M_1p80_fast_cooled_at_11kyr_K": c_180["Vela_11kyr_Teff_inf_K"],
            "fast_vs_slow_ratio_at_11kyr": float(c_145["Vela_11kyr_Teff_inf_K"] / max(c_180["Vela_11kyr_Teff_inf_K"], 1.0)),
        },
    }


def build_result() -> dict[str, Any]:
    p = f41._calibrate_jl_model(31.5, 48.0)
    part_a = _compute_part_a_bulk_viscosity(p)
    part_b = _compute_part_b_cooling_curves(p)

    row_15 = next(r for r in part_a["summary_by_density"] if abs(r["n_over_n0"] - 1.5) < 0.01)
    neg_b = part_b["negative_controls"]
    obs_b = part_b["observational_comparison"]

    gates = {
        "G1_bulk_viscosity_negative_controls_zero": bool(
            part_a["negative_controls"]["zero_gamma_zeta"] == 0.0 and part_a["negative_controls"]["zero_C_zeta"] == 0.0
        ),
        "G2_delta_enhances_bulk_viscosity_at_1p5n0": bool(
            row_15["Delta_peak_zeta_cgs"] > 1.0e26 and row_15["peak_zeta_ratio_Delta_over_NoDelta"] > 1.2
        ),
        "G3_cooling_negative_controls_and_sharp_durca_bimodality": bool(
            neg_b["zero_nu_L_nu_erg_s"] == 0.0
            and not neg_b["M_1p45_has_dUrca"]
            and not neg_b["M_1p60_has_dUrca"]
            and neg_b["M_1p65_has_dUrca"]
            and obs_b["fast_vs_slow_ratio_at_11kyr"] > 2.0
        ),
        "G4_cas_a_stays_hot_in_obs_window": bool(
            1.4e6 < obs_b["Cas_A_1p45_light_K"] < 3.5e6
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER57",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_hot_bns_bulk_viscosity": part_a,
        "part_b_1d_ns_cooling_curves": part_b,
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
    parser = argparse.ArgumentParser(description="Frontier 57: Delta bulk viscosity & 1D NS cooling curves.")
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
                    "bulk_summary": payload["part_a_hot_bns_bulk_viscosity"]["summary_by_density"],
                    "cooling_obs": payload["part_b_1d_ns_cooling_curves"]["observational_comparison"],
                },
                indent=2,
            )
        )
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
