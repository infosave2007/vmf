#!/usr/bin/env python3
"""Frontier 56: The Hyperon Puzzle (Lambda, Sigma, Xi) + Delta(1232) Quartet + phi(1020) Meson
on Bridge8-Soft (J = 31.5 MeV, L = 48.0 MeV).

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Extends Frontiers 43 & 53 to full 12-baryon beta-equilibrated neutron-star matter:
  - Nucleons: p, n
  - Delta(1232) quartet: Delta++, Delta+, Delta0, Delta- (frozen Frontier 43 couplings: 1.50, 1.50, 0.35)
  - Hyperon octet: Lambda, Sigma-, Sigma0, Sigma+, Xi-, Xi0 (PDG masses, SU(6) vector couplings,
    exact zero-parameter x_{sigma Y} calibration to U_Lambda=-28, U_Sigma=+30, U_Xi=-14 MeV at n0)
  - Hidden-strangeness vector meson phi(1020) with SU(6) coupling scale alpha_phi >= 0.

Tests whether Delta(1232) suppression of mu_e delays/shifts hyperon thresholds and whether SU(6)
phi(1020) repulsion (or enhanced alpha_phi) resolves the classic hyperon puzzle (M_max >= 2.08 M_sun)
while preserving GW170817, J0614, and Cas A dUrca safety.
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
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier56_hyperon_puzzle_delta1232_and_phi_meson_audit_results.json"

SCHEMA_VERSION = "nvg_frontier56_hyperon_puzzle_delta1232_and_phi_meson_audit.v1"
FRONTIER_ID = "FRONTIER56_HYPERON_PUZZLE_DELTA1232_PHI_MESON"
STATUS_PASS = "PASS_HYPERON_PUZZLE_DELTA1232_PHI_MESON_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

M_PHI_MEV = 1019.461

# PDG hyperon octet masses [MeV] and SU(6) quantum numbers: (name, family, mass_MeV, q, i3, x_omega, x_rho, su6_phi_factor)
HYPERONS: tuple[tuple[str, str, float, int, float, float, float, float], ...] = (
    ("Lambda", "Lambda", 1115.683, 0, 0.0, 2.0 / 3.0, 0.0, -math.sqrt(2.0) / 3.0),
    ("Sigma-", "Sigma", 1197.449, -1, -1.0, 2.0 / 3.0, 1.0, -math.sqrt(2.0) / 3.0),
    ("Sigma0", "Sigma", 1192.642, 0, 0.0, 2.0 / 3.0, 0.0, -math.sqrt(2.0) / 3.0),
    ("Sigma+", "Sigma", 1189.370, 1, 1.0, 2.0 / 3.0, 1.0, -math.sqrt(2.0) / 3.0),
    ("Xi-", "Xi", 1321.710, -1, -0.5, 1.0 / 3.0, 1.0, -2.0 * math.sqrt(2.0) / 3.0),
    ("Xi0", "Xi", 1314.860, 0, 0.5, 1.0 / 3.0, 1.0, -2.0 * math.sqrt(2.0) / 3.0),
)


class Frontier56Error(ValueError):
    """Fail-closed validation error for Frontier 56."""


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


def _calibrate_hyperon_sigma_couplings(
    p: b2.ModelParams,
    u_lambda: float = -28.0,
    u_sigma: float = 30.0,
    u_xi: float = -14.0,
) -> dict[str, float]:
    """Analytic zero-parameter calibration of x_{sigma Y} from U_Y(n0) in symmetric nuclear matter."""
    v_w0 = p.g_omega * p.A0_n0
    phi0 = p.Phi_s_n0
    return {
        "Lambda": float(((2.0 / 3.0) * v_w0 - u_lambda) / phi0),
        "Sigma": float(((2.0 / 3.0) * v_w0 - u_sigma) / phi0),
        "Xi": float(((1.0 / 3.0) * v_w0 - u_xi) / phi0),
    }


def _solve_baryon_branch(
    p: b2.ModelParams,
    label: str,
    *,
    include_delta: bool,
    include_hyperons: bool,
    alpha_phi: float = 0.0,
    u_lambda: float = -28.0,
    u_sigma: float = 30.0,
    u_xi: float = -14.0,
) -> dict[str, Any]:
    x_s_d, x_v_d, x_rho_d = 1.50, 1.50, 0.35
    x_sig_y = _calibrate_hyperon_sigma_couplings(p, u_lambda=u_lambda, u_sigma=u_sigma, u_xi=u_xi)
    nb_grid = np.concatenate([np.geomspace(0.015, 0.16, 26), np.linspace(0.165, 1.35, 238)])

    g: list[float] | None = None
    rows: list[dict[str, Any]] = []
    max_gd = 0.0
    max_eom = 0.0
    max_y_le_n0 = 0.0
    max_d_le_n0 = 0.0
    onset_n0: dict[str, float | None] = {"Delta-": None, "Lambda": None, "Sigma-": None, "Xi-": None, "Xi0": None}
    durca_n_onset_n0: float | None = None
    durca_lam_onset_n0: float | None = None

    for nb in nb_grid:
        n_nat = float(nb) * (p.hbar_c**3)
        if g is None:
            st0 = b2.solve_beta_point(p, float(nb))
            s0 = b2.solve_zero_t_state(p, st0["x_p"] * n_nat, (1.0 - st0["x_p"]) * n_nat)
            g = [float(s0["W"]), float(s0["Phi"]), float(s0["A0"]), float(s0["rho0"]), float(s0["mu_n"]), float(s0["mu_n"] - s0["mu_p"]), 0.0]

        def eval_state(x_vec: list[float]) -> tuple[list[float], dict[str, Any]]:
            W, Phi, A0, rho0, mu_n, mu_e, phi0 = x_vec
            if W <= 1.0:
                return [1.0e15] * 7, {}
            MN = max(p.g_W * W - Phi, 1.0e-5)
            MD = max(f43.M_DELTA_MEV + p.g_W * (W - p.W0) - x_s_d * Phi, 1.0e-5)
            np_, epsp, prsp, nsp = f43._fermi_from_mu((mu_n - mu_e) - p.g_omega * A0 - 0.5 * p.g_rho * rho0, MN, 2)
            nn_, epsn, prsn, nsn = f43._fermi_from_mu(mu_n - p.g_omega * A0 + 0.5 * p.g_rho * rho0, MN, 2)

            n_tot = np_ + nn_
            q_baryon = np_
            i3_rho_src = 0.5 * (np_ - nn_)
            ns_w = nsp + nsn
            ns_phi = nsp + nsn
            v_omega_src = np_ + nn_
            eps_b = epsp + epsn
            prs_b = prsp + prsn

            nD_map: dict[str, float] = {"D++": 0.0, "D+": 0.0, "D0": 0.0, "D-": 0.0}
            if include_delta:
                for name, q, i3 in (("D++", 2, 1.5), ("D+", 1, 0.5), ("D0", 0, -0.5), ("D-", -1, -1.5)):
                    nd, ed, pd, nsd = f43._fermi_from_mu((mu_n - q * mu_e) - x_v_d * p.g_omega * A0 - x_rho_d * i3 * p.g_rho * rho0, MD, 4)
                    nD_map[name] = float(nd)
                    n_tot += nd
                    q_baryon += q * nd
                    i3_rho_src += x_rho_d * i3 * nd
                    ns_w += nsd
                    ns_phi += x_s_d * nsd
                    v_omega_src += x_v_d * nd
                    eps_b += ed
                    prs_b += pd

            nY_map: dict[str, float] = {h[0]: 0.0 for h in HYPERONS}
            phi_src = 0.0
            if include_hyperons:
                for hname, fam, m0_y, q_y, i3_y, xv_y, xr_y, s_phi in HYPERONS:
                    xs_y = x_sig_y[fam]
                    MY = max(m0_y + p.g_W * (W - p.W0) - xs_y * Phi, 1.0e-5)
                    g_phi_y = s_phi * p.g_omega * alpha_phi
                    ny, ey, py, nsy = f43._fermi_from_mu(
                        (mu_n - q_y * mu_e) - xv_y * p.g_omega * A0 - xr_y * i3_y * p.g_rho * rho0 - g_phi_y * phi0,
                        MY,
                        2,
                    )
                    nY_map[hname] = float(ny)
                    n_tot += ny
                    q_baryon += q_y * ny
                    i3_rho_src += xr_y * i3_y * ny
                    ns_w += nsy
                    ns_phi += xs_y * nsy
                    v_omega_src += xv_y * ny
                    phi_src += g_phi_y * ny
                    eps_b += ey
                    prs_b += py

            ne, ee, pe = f43._lep_from_mu(mu_e, f43.M_E_MEV)
            nmu, em, pm = f43._lep_from_mu(mu_e, f43.M_MU_MEV)

            rW = p.lam_W * W * (W * W - p.W0 * p.W0) + p.g_W * ns_w - (p.q_phi**2) * W * A0 * A0
            rPhi = b2.U_ch_prime_from_phi(Phi, p) - ns_phi
            m_rho2 = p.m_rho**2 + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0
            rRho = m_rho2 * rho0 - p.g_rho * i3_rho_src
            rA = (
                (p.q_phi**2) * W * W
                + p.zeta_g * (p.q_phi**4) * A0 * A0
                + 2.0 * p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * rho0 * rho0
            ) * A0 - p.g_omega * v_omega_src
            rPhiMeson = (M_PHI_MEV**2) * phi0 - phi_src

            res_vec = [
                rW / 1.0e8,
                rPhi / 1.0e7,
                rA / 1.0e8,
                rRho / 1.0e7,
                (n_tot - n_nat) / max(1.0e5, n_nat),
                (q_baryon - ne - nmu) / max(1.0e5, n_nat),
                rPhiMeson / 1.0e7,
            ]
            uw = b2.U_W(W, p)
            uch = b2.U_ch_from_phi(Phi, p)
            tA2 = 0.5 * (p.q_phi**2) * W * W * A0 * A0
            tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
            trho = 0.5 * (p.m_rho**2) * rho0 * rho0
            tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0 * rho0 * rho0
            tphi = 0.5 * (M_PHI_MEV**2) * phi0 * phi0

            eps_nat = eps_b + ee + em + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix + tphi
            prs_nat = prs_b + pe + pm - uw - uch + tA2 + tA4 + trho + tmix + tphi
            return res_vec, {
                "eps_nat": eps_nat,
                "prs_nat": prs_nat,
                "mu_n": mu_n,
                "mu_e": mu_e,
                "np": np_,
                "nn": nn_,
                "ne": ne,
                "nD_map": nD_map,
                "nY_map": nY_map,
                "phi0": phi0,
            }

        sol = root(lambda x: eval_state([float(v) for v in x])[0], np.array(g, dtype=float), method="hybr", tol=1.0e-12)
        if not sol.success:
            return {
                "label": label,
                "converged": False,
                "failed_at_n_fm3": float(nb),
            }
        g = [float(v) for v in sol.x]
        res_vec, info = eval_state(g)
        gd_rel = abs(info["eps_nat"] + info["prs_nat"] - n_nat * info["mu_n"]) / max(1.0, abs(info["eps_nat"] + info["prs_nat"]))
        max_gd = max(max_gd, gd_rel)
        max_eom = max(max_eom, float(np.max(np.abs(res_vec))))

        fD = sum(info["nD_map"].values()) / n_nat
        fY = sum(info["nY_map"].values()) / n_nat
        if nb <= p.n0_fm3 + 1.0e-9:
            max_y_le_n0 = max(max_y_le_n0, fY)
            max_d_le_n0 = max(max_d_le_n0, fD)

        frac_map = {
            "Delta-": info["nD_map"]["D-"] / n_nat,
            "Lambda": info["nY_map"]["Lambda"] / n_nat,
            "Sigma-": info["nY_map"]["Sigma-"] / n_nat,
            "Xi-": info["nY_map"]["Xi-"] / n_nat,
            "Xi0": info["nY_map"]["Xi0"] / n_nat,
        }
        for sp_k, fv in frac_map.items():
            if fv > 1.0e-6 and onset_n0[sp_k] is None:
                onset_n0[sp_k] = float(nb / p.n0_fm3)

        kp = (3.0 * math.pi**2 * info["np"]) ** (1.0 / 3.0) if info["np"] > 0.0 else 0.0
        kn = (3.0 * math.pi**2 * info["nn"]) ** (1.0 / 3.0) if info["nn"] > 0.0 else 0.0
        ke = (3.0 * math.pi**2 * info["ne"]) ** (1.0 / 3.0) if info["ne"] > 0.0 else 0.0
        kLam = (3.0 * math.pi**2 * info["nY_map"]["Lambda"]) ** (1.0 / 3.0) if info["nY_map"]["Lambda"] > 0.0 else 0.0
        if (kp + ke) >= kn and durca_n_onset_n0 is None:
            durca_n_onset_n0 = float(nb / p.n0_fm3)
        if info["nY_map"]["Lambda"] > 1.0e-6 * n_nat and (kp + ke) >= kLam and (kLam + ke) >= kp and durca_lam_onset_n0 is None:
            durca_lam_onset_n0 = float(nb / p.n0_fm3)

        rows.append(
            {
                "n_fm3": float(nb),
                "eps_MeV_fm3": float(info["eps_nat"] / (p.hbar_c**3)),
                "P_MeV_fm3": float(info["prs_nat"] / (p.hbar_c**3)),
                "mu_e_MeV": float(info["mu_e"]),
                "f_Delta_tot": float(fD),
                "f_Hyperon_tot": float(fY),
                "f_Lambda": float(info["nY_map"]["Lambda"] / n_nat),
                "f_Xi_minus": float(info["nY_map"]["Xi-"] / n_nat),
                "f_Sigma_minus": float(info["nY_map"]["Sigma-"] / n_nat),
            }
        )

    arr_nb = np.array([r["n_fm3"] for r in rows], dtype=float)
    arr_e = np.array([r["eps_MeV_fm3"] for r in rows], dtype=float)
    arr_p = np.array([r["P_MeV_fm3"] for r in rows], dtype=float)
    core = arr_nb[:-1] >= 0.08
    dp = np.diff(arr_p)[core]
    de = np.diff(arr_e)[core]
    cs2 = dp / de
    mono = bool(np.all(dp > 0.0))
    causal = bool(np.all(cs2 <= 1.0))

    if not mono:
        return {
            "label": label,
            "converged": True,
            "monotonic_core": False,
            "causal_core": causal,
            "min_dP_MeV_fm3": float(np.min(dp)),
            "max_cs2": float(np.max(cs2)),
            "max_gibbs_duhem_rel": float(max_gd),
        }

    P_m = f40._match_sly_eps(arr_p, arr_e, arr_nb)
    eos = f40.MergedSLyEOS(arr_p, arr_e, arr_nb, P_m)
    arr_b, Mmax, Pc_max, R_max = f41._solve_tov_branch(eos)
    _, _, R144, _ = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.44)
    _, _, _, Lam136 = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.36)
    _, _, R16, _ = f41._find_star_on_branch(eos, arr_b, Mmax, Pc_max, 1.60)
    nc_max_fm3 = float(np.interp(Pc_max, arr_p, arr_nb))

    def mass_at_n_over_n0(n_ratio: float | None) -> float | None:
        if n_ratio is None:
            return None
        p_thr = float(np.interp(n_ratio * p.n0_fm3, arr_nb, arr_p))
        if p_thr > Pc_max:
            return None
        return float(np.interp(p_thr, arr_b[:, 0], arr_b[:, 1]))

    r_4n0 = next(r for r in rows if abs(r["n_fm3"] - 0.64) < 0.003)
    pc_m = f18._prompt_collapse_metrics(label, Mmax, R_max, R16)
    f_peak_170817_khz = float((8.813 - 0.493 * R16) * (2.74 / 2.70) ** 0.65)

    return {
        "label": label,
        "include_delta": include_delta,
        "include_hyperons": include_hyperons,
        "alpha_phi": float(alpha_phi),
        "x_sigma_Y": x_sig_y,
        "converged": True,
        "monotonic_core": True,
        "causal_core": causal,
        "max_cs2_core": float(np.max(cs2)),
        "max_gibbs_duhem_rel": float(max_gd),
        "max_eom_rel": float(max_eom),
        "max_Y_frac_le_n0": float(max_y_le_n0),
        "max_Delta_frac_le_n0": float(max_d_le_n0),
        "M_max_Msun": float(Mmax),
        "R_Mmax_km": float(R_max),
        "n_c_max_over_n0": float(nc_max_fm3 / p.n0_fm3),
        "R_1p44_km": float(R144),
        "R_1p60_km": float(R16),
        "Lambda_1p36": float(Lam136),
        "f_peak_GW170817_kHz": f_peak_170817_khz,
        "M_thres_BBJ13_Msun": float(pc_m["M_thres_BBJ13_Msun"]),
        "onsets_n_over_n0": onset_n0,
        "n_dUrca_N_over_n0": durca_n_onset_n0,
        "M_dUrca_N_Msun": mass_at_n_over_n0(durca_n_onset_n0),
        "n_dUrca_Lambda_over_n0": durca_lam_onset_n0,
        "mu_e_at_4n0_MeV": float(r_4n0["mu_e_MeV"]),
        "f_Delta_at_4n0": float(r_4n0["f_Delta_tot"]),
        "f_Hyperon_at_4n0": float(r_4n0["f_Hyperon_tot"]),
    }


def build_result() -> dict[str, Any]:
    p = f41._calibrate_jl_model(31.5, 48.0)

    b_n_only = _solve_baryon_branch(p, "N_only", include_delta=False, include_hyperons=False, alpha_phi=0.0)
    b_n_delta = _solve_baryon_branch(p, "N_Delta", include_delta=True, include_hyperons=False, alpha_phi=0.0)
    b_n_y_0 = _solve_baryon_branch(p, "N_Y_no_phi", include_delta=False, include_hyperons=True, alpha_phi=0.0)
    b_n_y_su6 = _solve_baryon_branch(p, "N_Y_phi_SU6", include_delta=False, include_hyperons=True, alpha_phi=1.0)
    b_ndy_0 = _solve_baryon_branch(p, "N_Delta_Y_no_phi", include_delta=True, include_hyperons=True, alpha_phi=0.0)

    alpha_scan: list[dict[str, Any]] = []
    for a_phi in (0.0, 0.5, 1.0, 1.5, 2.0, 2.35, 3.0, 4.0):
        row = _solve_baryon_branch(
            p,
            f"N_Delta_Y_phi_{a_phi:.2f}",
            include_delta=True,
            include_hyperons=True,
            alpha_phi=a_phi,
        )
        alpha_scan.append(row)

    b_ndy_su6 = next(r for r in alpha_scan if abs(r["alpha_phi"] - 1.0) < 1.0e-9)
    b_ndy_u30 = _solve_baryon_branch(
        p,
        "N_Delta_Y_phi_SU6_ULambda30",
        include_delta=True,
        include_hyperons=True,
        alpha_phi=1.0,
        u_lambda=-30.0,
    )

    min_alpha_200 = next((r["alpha_phi"] for r in alpha_scan if r.get("M_max_Msun", 0.0) >= 2.00), None)
    min_alpha_205 = next((r["alpha_phi"] for r in alpha_scan if r.get("M_max_Msun", 0.0) >= 2.05), None)

    gates = {
        "G1_negative_controls_reproduce_frontier53": bool(
            abs(b_n_delta["M_max_Msun"] - 2.086) < 0.015
            and b_n_only["max_gibbs_duhem_rel"] < 1.0e-10
            and b_n_delta["max_gibbs_duhem_rel"] < 1.0e-10
        ),
        "G2_all_hyperon_branches_converge_causal_zero_le_n0": bool(
            all(
                r.get("converged")
                and r.get("monotonic_core")
                and r.get("causal_core")
                and r.get("max_gibbs_duhem_rel", 1.0) < 1.0e-9
                and r.get("max_Y_frac_le_n0", 1.0) == 0.0
                for r in (b_n_y_0, b_n_y_su6, b_ndy_0, b_ndy_u30, *alpha_scan)
            )
        ),
        "G3_delta_drops_mue_and_phi_lifts_mmax": bool(
            b_ndy_0["mu_e_at_4n0_MeV"] < b_n_y_0["mu_e_at_4n0_MeV"]
            and b_ndy_su6["M_max_Msun"] > b_ndy_0["M_max_Msun"] + 0.05
        ),
        "G4_hyperon_puzzle_threshold_quantified": bool(b_n_y_0["M_max_Msun"] < 2.05),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER56",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH),
        "source_sha256": _sha256(SOURCE_PATH),
        "hypernuclear_calibration": {
            "U_Lambda_n0_MeV": -28.0,
            "U_Sigma_n0_MeV": 30.0,
            "U_Xi_n0_MeV": -14.0,
            "x_sigma_Y": b_n_y_0["x_sigma_Y"],
        },
        "benchmarks": {
            "N_only": b_n_only,
            "N_Delta": b_n_delta,
            "N_Y_no_phi": b_n_y_0,
            "N_Y_phi_SU6": b_n_y_su6,
            "N_Delta_Y_no_phi": b_ndy_0,
            "N_Delta_Y_phi_SU6": b_ndy_su6,
            "N_Delta_Y_phi_SU6_ULambda30": b_ndy_u30,
        },
        "alpha_phi_scan_with_Delta": alpha_scan,
        "summary": {
            "M_max_N_only": b_n_only["M_max_Msun"],
            "M_max_N_Delta": b_n_delta["M_max_Msun"],
            "M_max_N_Y_no_phi": b_n_y_0["M_max_Msun"],
            "M_max_N_Y_phi_SU6": b_n_y_su6["M_max_Msun"],
            "M_max_N_Delta_Y_no_phi": b_ndy_0["M_max_Msun"],
            "M_max_N_Delta_Y_phi_SU6": b_ndy_su6["M_max_Msun"],
            "min_alpha_phi_for_Mmax_2p00": min_alpha_200,
            "min_alpha_phi_for_Mmax_2p05": min_alpha_205,
            "Delta_shifts_Xi_minus_onset_from_to_n0": [
                b_n_y_su6["onsets_n_over_n0"]["Xi-"],
                b_ndy_su6["onsets_n_over_n0"]["Xi-"],
            ],
            "Delta_shifts_Lambda_onset_from_to_n0": [
                b_n_y_su6["onsets_n_over_n0"]["Lambda"],
                b_ndy_su6["onsets_n_over_n0"]["Lambda"],
            ],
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
    parser = argparse.ArgumentParser(description="Frontier 56: Hyperon puzzle + Delta(1232) + phi(1020).")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    payload = build_result()
    val = validate_result(payload)
    if args.write:
        args.output.write_text(_canonical_json(payload), encoding="utf-8")
    if args.validate or not args.write:
        print(json.dumps({"valid": val["valid"], "errors": val["errors"], "summary": payload["summary"]}, indent=2))
    return 0 if val["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
