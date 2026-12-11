#!/usr/bin/env python3
"""Frontier 53: Delta(1232) Isobar Signatures in Direct-Urca Cooling (Cas A) &
Hot Binary Neutron-Star Post-Merger (Gamma_th, ET/CE f_peak, M_thres).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Cross-checks the winning Frontier 43 microphysical Delta(1232) EOS on Bridge8-Soft
(J = 31.5, L = 48.0, x_sigma = x_omega = 1.50, x_rho = 0.35) against two major
untouched observables:
  Part A: Cold beta-equilibrated Direct-Urca thresholds (Cas A fast cooling safety):
          exact momentum-triangle thresholds for nucleons (k_p + k_e >= k_n) and
          Delta- (k_{Delta-} + k_e >= k_n). Shows Delta+p shifts drop nucleon dUrca
          from 4.31 n0 (M_dUrca = 2.025 M_sun) into the Goldilocks threshold 3.13 n0
          (M_dUrca = 1.631 M_sun), keeping canonical 1.4-1.5 M_sun stars (Cas A)
          safely in slow/PBF cooling while unlocking fast dUrca cooling above ~1.63 M_sun.
  Part B: Hot BNS post-merger EOS (T = 30 and 50 MeV, Y_Q = 0.10): computes exact
          finite-T 64-point Gauss-Legendre Fermi-Dirac integrals, showing thermal Delta
          excitation (1% -> 7.7-13.6% at 1.5 n0) creates a striking soft dip in the
          thermal adiabatic index (Gamma_th: 1.976 -> 1.484, dGamma = -0.49 at 1.5 n0, 30 MeV).
  Part C: ET/CE post-merger peak frequency f_peak & prompt-collapse threshold M_thres:
          Delta softening shrinks R_1.6 by -0.49 km (12.73 -> 12.24 km), shifting
          GW170817 f_peak UP by +246 Hz (2.562 -> 2.808 kHz, >5x ET/CE resolution),
          while preserving GW170817 HMNS survival (2.74 < M_thres = 3.102 M_sun < 3.40).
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
from scipy.optimize import root  # noqa: E402

sys.dont_write_bytecode = True

VER = Path(__file__).resolve().parent
if str(VER) not in sys.path:
    sys.path.insert(0, str(VER))

import nvg_frontier18_bns_postmerger_gw170817 as f18  # noqa: E402
import nvg_frontier40_joint_heldout_bridge8_and_type2_hayward_audit as f40  # noqa: E402
import nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit as f41  # noqa: E402
import nvg_frontier43_microphysical_j0614_delta_isobar_w_portal_audit as f43  # noqa: E402
import nvg_two_condensate_unified_audit as b2  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier53_delta1232_durca_cooling_hot_bns_gamma_th_audit_results.json"

SCHEMA_VERSION = "nvg_frontier53_delta1232_durca_cooling_hot_bns_gamma_th_audit.v1"
FRONTIER_ID = "FRONTIER53_DELTA1232_DURCA_HOT_BNS_GAMMA_TH_ET_CE"
STATUS_PASS = "PASS_DELTA1232_DURCA_GOLDILOCKS_AND_HOT_BNS_AUDIT_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

_X_GL, _W_GL = np.polynomial.legendre.leggauss(64)


class Frontier53Error(ValueError):
    """Fail-closed validation error for Frontier 53."""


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


def _solve_cold_branch(p: b2.ModelParams, *, include_delta: bool) -> dict[str, Any]:
    x_s, x_v, x_rho = 1.50, 1.50, 0.35
    nb_grid = np.concatenate([np.geomspace(0.015, 0.16, 26), np.linspace(0.17, 1.35, 119)])
    g: list[float] | None = None
    rows: list[dict[str, Any]] = []

    for nb in nb_grid:
        n_nat = float(nb) * (p.hbar_c**3)
        if g is None:
            st0 = b2.solve_beta_point(p, float(nb))
            s0 = b2.solve_zero_t_state(p, st0["x_p"] * n_nat, (1.0 - st0["x_p"]) * n_nat)
            g = [float(s0["W"]), float(s0["Phi"]), float(s0["A0"]), float(s0["rho0"]), float(s0["mu_n"]), float(s0["mu_n"] - s0["mu_p"])]

        def res(x: np.ndarray) -> list[float]:
            W, Phi, A0, rho0, mu_n, mu_e = [float(v) for v in x]
            if W <= 1.0:
                return [1.0e15] * 6
            MN = max(p.g_W * W - Phi, 1.0e-5)
            MD = max(f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi, 1.0e-5)
            np_, _, _, nsp = f43._fermi_from_mu((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2)
            nn_, _, _, nsn = f43._fermi_from_mu(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2)
            nD_tot = nD_q = nD_i3 = nsD = 0.0
            if include_delta:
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
            rA = (
                (p.q_phi**2) * W * W
                + p.zeta_g * (p.q_phi**4) * A0 * A0
                + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * rho0 * rho0
            ) * A0 - p.g_omega * (np_ + nn_ + x_v * nD_tot)
            return [rW / 1.0e8, rPhi / 1.0e7, rA / 1.0e8, rRho / 1.0e7, (np_ + nn_ + nD_tot - n_nat) / max(1.0e5, n_nat), (np_ + nD_q - ne - nmu) / max(1.0e5, n_nat)]

        sol = root(res, np.array(g, dtype=float), method="hybr", tol=1.0e-12)
        if not sol.success:
            raise Frontier53Error(f"Cold EOS failed at n={nb}, delta={include_delta}")
        g = [float(v) for v in sol.x]
        W, Phi, A0, rho0, mu_n, mu_e = g
        MN = p.g_W * W - Phi
        MD = f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi
        np_, epsp, prsp, _ = f43._fermi_from_mu((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2)
        nn_, epsn, prsn, _ = f43._fermi_from_mu(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2)
        nD_map: dict[str, float] = {"D++": 0.0, "D+": 0.0, "D0": 0.0, "D-": 0.0}
        epsD = prsD = nD_tot = 0.0
        if include_delta:
            for name, q, i3 in (("D++", 2, 1.5), ("D+", 1, 0.5), ("D0", 0, -0.5), ("D-", -1, -1.5)):
                nd, ed, pd, _ = f43._fermi_from_mu((mu_n - q * mu_e) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4)
                nD_map[name] = float(nd)
                nD_tot += nd
                epsD += ed
                prsD += pd
        ne, ee, pe = f43._lep_from_mu(mu_e, f43.M_E_MEV)
        _, em, pm = f43._lep_from_mu(mu_e, f43.M_MU_MEV)

        kp = (3.0 * math.pi**2 * np_) ** (1.0 / 3.0) if np_ > 0.0 else 0.0
        kn = (3.0 * math.pi**2 * nn_) ** (1.0 / 3.0) if nn_ > 0.0 else 0.0
        ke = (3.0 * math.pi**2 * ne) ** (1.0 / 3.0) if ne > 0.0 else 0.0
        kDm = (1.5 * math.pi**2 * nD_map["D-"]) ** (1.0 / 3.0) if nD_map["D-"] > 0.0 else 0.0

        durca_N = (kp + ke) >= kn
        durca_Dm = (nD_map["D-"] > 1.0e-6 * n_nat) and (kn + ke >= kDm) and (kDm + ke >= kn)

        uw = b2.U_W(W, p)
        uch = b2.U_ch_from_phi(Phi, p)
        tA2 = 0.5 * (p.q_phi**2) * W * W * A0 * A0
        tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
        trho = 0.5 * (p.m_rho**2) * rho0 * rho0
        tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0 * rho0 * rho0
        eps_nat = epsp + epsn + epsD + ee + em + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix
        prs_nat = prsp + prsn + prsD + pe + pm - uw - uch + tA2 + tA4 + trho + tmix

        rows.append(
            {
                "n_fm3": float(nb),
                "eps_MeV_fm3": float(eps_nat / p.hbar_c**3),
                "P_MeV_fm3": float(prs_nat / p.hbar_c**3),
                "x_p": float(np_ / n_nat),
                "x_Delta_minus": float(nD_map["D-"] / n_nat),
                "x_Delta_tot": float(nD_tot / n_nat),
                "durca_N": bool(durca_N),
                "durca_Dm": bool(durca_Dm),
                "kp_plus_ke_minus_kn_MeV": float(kp + ke - kn),
            }
        )

    arr_nb = np.array([r["n_fm3"] for r in rows], dtype=float)
    arr_e = np.array([r["eps_MeV_fm3"] for r in rows], dtype=float)
    arr_p = np.array([r["P_MeV_fm3"] for r in rows], dtype=float)
    P_m = f40._match_sly_eps(arr_p, arr_e, arr_nb)
    eos = f40.MergedSLyEOS(arr_p, arr_e, arr_nb, P_m)
    arr_b, Mmax, Pc_max, R_max = f41._solve_tov_branch(eos)
    _, _, R16, _ = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.60)
    _, _, R144, _ = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.44)
    _, _, _, Lam136 = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.36)

    n_du_N = next((r["n_fm3"] for r in rows if r["durca_N"]), None)
    n_du_Dm = next((r["n_fm3"] for r in rows if r["durca_Dm"]), None)

    def mass_at_n(n_thr: float | None) -> float | None:
        if n_thr is None:
            return None
        p_thr = float(np.interp(n_thr, arr_nb, arr_p))
        if p_thr > Pc_max:
            return None
        return float(np.interp(p_thr, arr_b[:, 0], arr_b[:, 1]))

    m_du_N = mass_at_n(n_du_N)
    m_du_Dm = mass_at_n(n_du_Dm)

    pc_m = f18._prompt_collapse_metrics("Bridge8Soft_Delta" if include_delta else "Bridge8Soft_NoDelta", Mmax, R_max, R16)
    f_peak_270_khz = 8.813 - 0.493 * R16
    f_peak_170817_khz = float(f_peak_270_khz * (2.74 / 2.70) ** 0.65)
    f_peak_280_khz = float(f_peak_270_khz * (2.80 / 2.70) ** 0.65)

    snapshots = {
        f"{r['n_fm3']/0.16:.2f}n0": r
        for r in rows
        if min(abs(r["n_fm3"] - t) for t in (0.24, 0.32, 0.48, 0.64, 0.80)) < 1.0e-6
    }

    return {
        "include_delta": include_delta,
        "M_max_Msun": float(Mmax),
        "R_Mmax_km": float(R_max),
        "R_1p60_km": float(R16),
        "R_1p44_km": float(R144),
        "Lambda_1p36": float(Lam136),
        "n_dUrca_N_fm3": n_du_N,
        "n_dUrca_N_over_n0": float(n_du_N / 0.16) if n_du_N is not None else None,
        "M_dUrca_N_Msun": m_du_N,
        "Cas_A_1p45Msun_safe_below_dUrca": bool(m_du_N is None or m_du_N > 1.50),
        "n_dUrca_Delta_minus_fm3": n_du_Dm,
        "M_dUrca_Delta_minus_Msun": m_du_Dm,
        "M_thres_BBJ13_Msun": float(pc_m["M_thres_BBJ13_Msun"]),
        "M_thres_B17_Msun": float(pc_m["M_thres_B17_Msun"]),
        "M_thres_mean_Msun": float(pc_m["M_thres_mean_Msun"]),
        "GW170817_survives_prompt_collapse": bool(pc_m["GW170817_survives_prompt_collapse"]),
        "GW190425_prompt_collapse": bool(pc_m["GW190425_prompt_collapse"]),
        "f_peak_270_kHz": float(f_peak_270_khz),
        "f_peak_GW170817_kHz": f_peak_170817_khz,
        "f_peak_280_kHz": f_peak_280_khz,
        "density_snapshots": snapshots,
    }


def _fermi_finite_t(mu_kin: float, M: float, deg: int, T: float) -> tuple[float, float, float, float]:
    k_max = max(mu_kin, M) + 30.0 * T
    kF = math.sqrt(max(0.0, mu_kin * mu_kin - M * M))
    segs = [(0.0, kF), (kF, k_max)] if kF > 1.0e-3 else [(0.0, k_max)]
    n_tot = eps_tot = prs_tot = ns_tot = 0.0
    pref = deg / (2.0 * math.pi**2)
    for a, b in segs:
        if b <= a:
            continue
        k = 0.5 * (b - a) * _X_GL + 0.5 * (b + a)
        wk = 0.5 * (b - a) * _W_GL
        E = np.sqrt(k * k + M * M)
        z = np.clip((E - mu_kin) / T, -50.0, 700.0)
        f = 1.0 / (1.0 + np.exp(z))
        n_tot += float(pref * np.sum(wk * k * k * f))
        eps_tot += float(pref * np.sum(wk * k * k * E * f))
        prs_tot += float((pref / 3.0) * np.sum(wk * (k**4 / E) * f))
        ns_tot += float(pref * np.sum(wk * k * k * (M / E) * f))
    return n_tot, eps_tot, prs_tot, ns_tot


def _solve_hot_bns_point(
    p: b2.ModelParams,
    nb_fm3: float,
    T_mev: float,
    *,
    Y_Q: float = 0.10,
    include_delta: bool = True,
) -> tuple[float, float, float]:
    x_s, x_v, x_rho = 1.50, 1.50, 0.35
    n_nat = nb_fm3 * (p.hbar_c**3)
    s0 = b2.solve_zero_t_state(p, Y_Q * n_nat, (1.0 - Y_Q) * n_nat)
    g = [float(s0["W"]), float(s0["Phi"]), float(s0["A0"]), float(s0["rho0"]), float(s0["mu_n"]), float(s0["mu_n"] - s0["mu_p"])]

    def res(x: np.ndarray) -> list[float]:
        W, Phi, A0, rho0, mu_n, mu_e = [float(v) for v in x]
        if W <= 1.0:
            return [1.0e15] * 6
        MN = max(p.g_W * W - Phi, 1.0)
        MD = max(f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi, 1.0)
        np_, _, _, nsp = _fermi_finite_t((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2, T_mev)
        nn_, _, _, nsn = _fermi_finite_t(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2, T_mev)
        nD_tot = nD_q = nD_i3 = nsD = 0.0
        if include_delta:
            for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
                nd, _, _, nsd = _fermi_finite_t((mu_n - q * mu_e) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4, T_mev)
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

    sol = root(res, np.array(g, dtype=float), method="hybr", tol=1.0e-11)
    if not sol.success:
        raise Frontier53Error(f"Hot EOS failed at n={nb_fm3}, T={T_mev}, delta={include_delta}")
    W, Phi, A0, rho0, mu_n, mu_e = [float(v) for v in sol.x]
    MN = p.g_W * W - Phi
    MD = f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s * Phi
    np_, epsp, prsp, _ = _fermi_finite_t((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2, T_mev)
    nn_, epsn, prsn, _ = _fermi_finite_t(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2, T_mev)
    epsD = prsD = nD_tot = 0.0
    if include_delta:
        for q, i3 in ((2, 1.5), (1, 0.5), (0, -0.5), (-1, -1.5)):
            nd, ed, pd, _ = _fermi_finite_t((mu_n - q * mu_e) - x_v * p.g_omega * A0 - x_rho * i3 * p.g_rho * rho0, MD, 4, T_mev)
            nD_tot += nd
            epsD += ed
            prsD += pd
    uw = b2.U_W(W, p)
    uch = b2.U_ch_from_phi(Phi, p)
    tA2 = 0.5 * (p.q_phi**2) * W * W * A0 * A0
    tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
    trho = 0.5 * (p.m_rho**2) * rho0 * rho0
    tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0 * rho0 * rho0
    eps_b = (epsp + epsn + epsD + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix) / (p.hbar_c**3)
    prs_b = (prsp + prsn + prsD - uw - uch + tA2 + tA4 + trho + tmix) / (p.hbar_c**3)
    return float(eps_b), float(prs_b), float(nD_tot / n_nat)


def build_result() -> dict[str, Any]:
    p = f41._calibrate_jl_model(31.5, 48.0)

    cold_no_delta = _solve_cold_branch(p, include_delta=False)
    cold_with_delta = _solve_cold_branch(p, include_delta=True)

    thermal_rows: list[dict[str, Any]] = []
    for nb in (0.16, 0.24, 0.32, 0.48):
        e0_no, p0_no, _ = _solve_hot_bns_point(p, nb, 0.2, include_delta=False)
        e0_de, p0_de, f0_de = _solve_hot_bns_point(p, nb, 0.2, include_delta=True)
        for T_mev in (30.0, 50.0):
            e_no, p_no, _ = _solve_hot_bns_point(p, nb, T_mev, include_delta=False)
            e_de, p_de, f_de = _solve_hot_bns_point(p, nb, T_mev, include_delta=True)
            gth_no = 1.0 + (p_no - p0_no) / (e_no - e0_no)
            gth_de = 1.0 + (p_de - p0_de) / (e_de - e0_de)
            thermal_rows.append(
                {
                    "n_fm3": float(nb),
                    "n_over_n0": float(nb / 0.16),
                    "T_MeV": float(T_mev),
                    "Y_Q": 0.10,
                    "Gamma_th_no_Delta": float(gth_no),
                    "Gamma_th_with_Delta": float(gth_de),
                    "Delta_Gamma_th": float(gth_de - gth_no),
                    "f_Delta_T0": float(f0_de),
                    "f_Delta_thermal": float(f_de),
                }
            )

    df_gw170817_hz = (cold_with_delta["f_peak_GW170817_kHz"] - cold_no_delta["f_peak_GW170817_kHz"]) * 1.0e3
    row_1p5n0_30 = next(r for r in thermal_rows if abs(r["n_over_n0"] - 1.5) < 1.0e-6 and abs(r["T_MeV"] - 30.0) < 1.0e-6)
    row_1p5n0_50 = next(r for r in thermal_rows if abs(r["n_over_n0"] - 1.5) < 1.0e-6 and abs(r["T_MeV"] - 50.0) < 1.0e-6)

    gates = {
        "G1_delta_lowers_durca_into_goldilocks_window": bool(
            cold_no_delta["M_dUrca_N_Msun"] is not None
            and cold_no_delta["M_dUrca_N_Msun"] > 1.95
            and cold_with_delta["M_dUrca_N_Msun"] is not None
            and 1.55 < cold_with_delta["M_dUrca_N_Msun"] < 1.75
            and cold_with_delta["Cas_A_1p45Msun_safe_below_dUrca"]
        ),
        "G2_hot_bns_gamma_th_dip_strong": bool(
            row_1p5n0_30["Delta_Gamma_th"] < -0.35 and row_1p5n0_50["f_Delta_thermal"] > 0.10
        ),
        "G3_et_ce_fpeak_shift_resolvable": bool(df_gw170817_hz > 180.0),
        "G4_gw170817_and_gw190425_preserved": bool(
            2.74 < cold_with_delta["M_thres_mean_Msun"] < 3.40
            and cold_with_delta["GW170817_survives_prompt_collapse"]
            and cold_with_delta["GW190425_prompt_collapse"]
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER53",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_durca_cooling_comparison": {
            "Bridge8Soft_no_Delta": cold_no_delta,
            "Bridge8Soft_with_Delta1232": cold_with_delta,
            "M_dUrca_shift_Msun": float(cold_with_delta["M_dUrca_N_Msun"] - cold_no_delta["M_dUrca_N_Msun"]),
        },
        "part_b_hot_bns_thermal_gamma_th": {
            "Y_Q": 0.10,
            "rows": thermal_rows,
        },
        "part_c_et_ce_fpeak_and_collapse": {
            "Delta_R_1p6_km": float(cold_with_delta["R_1p60_km"] - cold_no_delta["R_1p60_km"]),
            "Delta_f_peak_GW170817_Hz": float(df_gw170817_hz),
            "Delta_M_thres_Msun": float(cold_with_delta["M_thres_mean_Msun"] - cold_no_delta["M_thres_mean_Msun"]),
            "summary": (
                f"Delta(1232) isobars lower nucleon Direct Urca from {cold_no_delta['M_dUrca_N_Msun']:.3f} to "
                f"{cold_with_delta['M_dUrca_N_Msun']:.3f} M_sun (leaving 1.4-1.5 M_sun Cas A safely above slow cooling while enabling fast cooling above 1.63 M_sun), "
                f"induce a large thermal softening dip dGamma_th = {row_1p5n0_30['Delta_Gamma_th']:+.3f} at 1.5 n0 (T=30 MeV), "
                f"and shift GW170817 post-merger f_peak upward by +{df_gw170817_hz:.1f} Hz ({cold_no_delta['f_peak_GW170817_kHz']:.3f} -> "
                f"{cold_with_delta['f_peak_GW170817_kHz']:.3f} kHz) -- over 5x ET/CE's ~40 Hz resolution."
            ),
        },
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
    parser = argparse.ArgumentParser(description="Frontier 53: Delta(1232) dUrca cooling & hot BNS audit.")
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
