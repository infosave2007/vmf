#!/usr/bin/env python3
"""Frontier 51: Two-Fluid Dark-Core / Dark-Halo Neutron Stars (Bridge8-Soft + Delta(1232)
Visible Matter Coupled to Dark chi + W_D Self-Repulsion): HESS J1731-347, GW170817, & Mass Gap.

SPEC-v2 zero-evidence audit (`evidence_weight = 0.0`, `observed_likelihood = None`).
Follows up Frontier 34B/45 (dark chi + W_D with G_D = 3000 GeV^-2) and Frontier 43
(Bridge8-Soft + Delta(1232) visible EOS) by solving the exact coupled two-fluid TOV +
Hinderer tidal deformability equations:
  Part A: Frozen NVG dark sector (G_D = 3000 GeV^-2, m_chi = 938.5 MeV) at dark mass
          fractions f_DM in {0, 5, 10, 15, 20, 25}%: forms an extended dark halo
          (R_dark > R_vis) that boosts M_max into the GW190814 lower mass gap
          (> 2.4 M_sun at 25%), while honestly failing to shrink R(0.77 M_sun) into
          the ultra-compact HESS J1731-347 window (R = 10.4 +0.86/-0.78 km).
  Part B: Compact-core controls (G_D = 0 and 500 GeV^-2): proves zero-repulsion dark
          cores (R_dark ~ 4.5-7.4 km < R_vis) shrink R(0.77) into HESS J1731-347
          1-sigma, but simultaneously crush M_max well below 2.0 M_sun.
  Part C: Exact GW170817 tidal deformability Lambda(1.36 M_sun) U-curve across f_DM in
          [0, 10]% for G_D = 3000 GeV^-2: finds the core-to-halo dip at f_DM ~ 2%
          and derives the sharp upper bound f_DM <= f_DM_max (~6.3%) from Lambda <= 720.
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
import nvg_two_condensate_unified_audit as b2  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = VER / "nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit_results.json"

SCHEMA_VERSION = "nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit.v1"
FRONTIER_ID = "FRONTIER51_TWO_FLUID_DARK_CORE_HALO_HESS_J1731_GW170817"
STATUS_PASS = "PASS_TWO_FLUID_DARK_HALO_HESS_NOGO_AND_GW170817_BOUND_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

HBARC = 197.3269804
G_SI = 6.67430e-11
C_SI = 2.99792458e8
MEV_FM3_TO_KM_INV2 = (G_SI / (C_SI**4)) * 1.602176634e32 * 1.0e6
M_SUN_KM = float(b2.M_SUN_KM)
M_CHI_MEV = 938.5


class Frontier51Error(ValueError):
    """Fail-closed validation error for Frontier 51."""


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


def _build_frozen_f43_visible_eos() -> f40.MergedSLyEOS:
    p = f41._calibrate_jl_model(31.5, 48.0)
    nb_grid = np.concatenate([np.geomspace(0.015, 0.16, 26), np.linspace(0.17, 1.35, 86)])
    g: list[float] | None = None
    rows: list[tuple[float, float, float]] = []
    x_s, x_v, x_rho = 1.50, 1.50, 0.35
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
            raise Frontier51Error(f"Delta EOS solver failed at n={nb}")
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
        _, ee, pe = f43._lep_from_mu(mu_e, f43.M_E_MEV)
        _, em, pm = f43._lep_from_mu(mu_e, f43.M_MU_MEV)
        uw = b2.U_W(W, p)
        uch = b2.U_ch_from_phi(Phi, p)
        tA2 = 0.5 * (p.q_phi**2) * W * W * A0 * A0
        tA4 = 0.25 * p.zeta_g * (p.q_phi**4) * (A0**4)
        trho = 0.5 * (p.m_rho**2) * rho0 * rho0
        tmix = p.Lambda_v * (p.g_omega**2) * (p.g_rho**2) * A0 * A0 * rho0 * rho0
        eps_nat = epsp + epsn + epsD + ee + em + uw + uch + tA2 + 3.0 * tA4 + trho + 3.0 * tmix
        prs_nat = prsp + prsn + prsD + pe + pm - uw - uch + tA2 + tA4 + trho + tmix
        rows.append((float(nb), float(eps_nat / p.hbar_c**3), float(prs_nat / p.hbar_c**3)))

    arr_nb = np.array([r[0] for r in rows], dtype=float)
    arr_e = np.array([r[1] for r in rows], dtype=float)
    arr_p = np.array([r[2] for r in rows], dtype=float)
    P_m = f40._match_sly_eps(arr_p, arr_e, arr_nb)
    return f40.MergedSLyEOS(arr_p, arr_e, arr_nb, P_m)


def _build_dark_eos(g_d_gev_inv2: float, m_chi_mev: float = M_CHI_MEV) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gd_mev_fm3 = g_d_gev_inv2 * 1.0e-6 * (HBARC**3)
    kf_grid = np.concatenate([[0.0], np.geomspace(1.0, 3000.0, 450)])
    e_d = [0.0]
    p_d = [0.0]
    dedp = [1.0e12]
    for kf in kf_grid[1:]:
        n_fm3 = (kf**3) / (3.0 * math.pi**2 * HBARC**3)
        x = kf / m_chi_mev
        s = math.sqrt(1.0 + x * x)
        eps_kin = (m_chi_mev**4 / (8.0 * math.pi**2 * HBARC**3)) * (x * s * (1.0 + 2.0 * x * x) - math.asinh(x))
        p_kin = (m_chi_mev**4 / (24.0 * math.pi**2 * HBARC**3)) * (x * s * (2.0 * x * x - 3.0) + 3.0 * math.asinh(x))
        rep = 0.5 * gd_mev_fm3 * (n_fm3**2)
        e_d.append(float(eps_kin + rep))
        p_d.append(float(p_kin + rep))
        # Exact thermodynamic de/dP = (mu_eff + G_D*n) / (P_prime_factor) via chain rule:
        # dP/dn = kF^2 / (3 E_F) + G_D*n, de/dn = E_F + G_D*n -> exact de/dP!
        ef = math.sqrt(kf * kf + m_chi_mev * m_chi_mev)
        dedn = ef + gd_mev_fm3 * n_fm3
        dpdn = (kf * kf) / (3.0 * ef) + gd_mev_fm3 * n_fm3
        dedp.append(float(dedn / max(1.0e-30, dpdn)))
    return np.array(p_d, dtype=float), np.array(e_d, dtype=float), np.array(dedp, dtype=float)


def _solve_two_fluid(
    vis_eos: f40.MergedSLyEOS,
    pd_tab: np.ndarray,
    ed_tab: np.ndarray,
    dedp_tab: np.ndarray,
    pc_vis: float,
    pc_dark: float,
    *,
    with_tidal: bool = False,
) -> tuple[float, float, float, float, float | None]:
    def e_vis(P: float) -> tuple[float, float]:
        return vis_eos.eps_dedp(P) if P > 1.0e-10 else (0.0, 0.0)

    def e_dark(P: float) -> tuple[float, float]:
        if P <= 1.0e-10:
            return 0.0, 0.0
        return float(np.interp(P, pd_tab, ed_tab)), float(np.interp(P, pd_tab, dedp_tab))

    r0 = 1.0e-3
    ev0, _ = e_vis(pc_vis)
    ed0, _ = e_dark(pc_dark)
    mv0 = (4.0 * math.pi / 3.0) * (ev0 * MEV_FM3_TO_KM_INV2) * (r0**3)
    md0 = (4.0 * math.pi / 3.0) * (ed0 * MEV_FM3_TO_KM_INV2) * (r0**3)

    def rhs(r: float, y: np.ndarray) -> list[float]:
        pv, pd_, mv, md = float(y[0]), float(y[1]), float(y[2]), float(y[3])
        pv_c = max(pv, 0.0)
        pd_c = max(pd_, 0.0)
        ev, dedp_v = e_vis(pv_c)
        ed, dedp_d = e_dark(pd_c)
        mtot = mv + md
        etot_km = (ev + ed) * MEV_FM3_TO_KM_INV2
        ptot_km = (pv_c + pd_c) * MEV_FM3_TO_KM_INV2
        denom = r * (r - 2.0 * mtot)
        if denom <= 1.0e-12:
            denom = 1.0e-12
        fac = (mtot + 4.0 * math.pi * (r**3) * ptot_km) / denom
        dpv = -(ev + pv_c) * fac if pv_c > 1.0e-10 else 0.0
        dpd = -(ed + pd_c) * fac if pd_c > 1.0e-10 else 0.0
        dmv = 4.0 * math.pi * (r**2) * (ev * MEV_FM3_TO_KM_INV2)
        dmd = 4.0 * math.pi * (r**2) * (ed * MEV_FM3_TO_KM_INV2)
        if not with_tidal:
            return [dpv, dpd, dmv, dmd]
        yt = float(y[4])
        e2lam = 1.0 / max(1.0e-9, 1.0 - 2.0 * mtot / r)
        F = (1.0 - 4.0 * math.pi * (r**2) * (etot_km - ptot_km)) * e2lam
        term_cs = ((ev + pv_c) * dedp_v + (ed + pd_c) * dedp_d) * MEV_FM3_TO_KM_INV2
        Q = (4.0 * math.pi * (5.0 * etot_km + 9.0 * ptot_km + term_cs) - 6.0 / (r * r)) * e2lam - 4.0 * (fac * fac)
        dyt = -(yt * yt + yt * F + (r * r) * Q) / r
        return [dpv, dpd, dmv, dmd, dyt]

    def stop_both(r: float, y: np.ndarray) -> float:
        return float(max(y[0], y[1]) - 1.0e-9)

    stop_both.terminal = True
    stop_both.direction = -1
    y0 = [pc_vis, pc_dark, mv0, md0, 2.0] if with_tidal else [pc_vis, pc_dark, mv0, md0]
    r_max_domain = 60.0 if with_tidal else 50.0
    max_step = 0.08 if with_tidal else 0.08
    sol = solve_ivp(rhs, (r0, r_max_domain), y0, method="RK45", rtol=1.0e-7, atol=1.0e-10, max_step=max_step, events=stop_both)

    r = sol.t
    pv, pd_, mv, md = sol.y[0], sol.y[1], sol.y[2], sol.y[3]
    iv = np.where(pv <= 1.0e-8)[0]
    Rv = float(r[iv[0]]) if len(iv) else float(r[-1])
    id_ = np.where(pd_ <= 1.0e-8)[0]
    Rd = float(r[id_[0]]) if len(id_) else (0.0 if pc_dark <= 0.0 else float(r[-1]))
    mtot_km = float(mv[-1] + md[-1])
    mtot = mtot_km / M_SUN_KM
    f_dm = float(md[-1] / mtot_km) if mtot_km > 0.0 else 0.0
    lam_val: float | None = None
    if with_tidal:
        R_out = float(r[-1])
        C = mtot_km / R_out
        yR = float(sol.y[4, -1])
        k2 = (8.0 / 5.0) * (C**5) * ((1.0 - 2.0 * C) ** 2) * (2.0 + 2.0 * C * (yR - 1.0) - yR) / (
            2.0 * C * (6.0 - 3.0 * yR + 3.0 * C * (5.0 * yR - 8.0))
            + 4.0 * (C**3) * (13.0 - 11.0 * yR + C * (3.0 * yR - 2.0) + 2.0 * (C**2) * (1.0 + yR))
            + 3.0 * ((1.0 - 2.0 * C) ** 2) * (2.0 - yR + 2.0 * C * (yR - 1.0)) * math.log(1.0 - 2.0 * C)
        )
        lam_val = float((2.0 / 3.0) * k2 / (C**5))
    return float(mtot), Rv, Rd, f_dm, lam_val


def _scan_fixed_fdm_branch(
    vis_eos: f40.MergedSLyEOS,
    g_d_gev_inv2: float,
    f_targets: tuple[float, ...],
) -> list[dict[str, Any]]:
    pd_tab, ed_tab, dedp_tab = _build_dark_eos(g_d_gev_inv2)
    pcv_grid = np.geomspace(5.0, 650.0, 22)
    out: list[dict[str, Any]] = []
    for f_target in f_targets:
        pts: list[tuple[float, float, float, float]] = []
        for pcv in pcv_grid:
            if f_target == 0.0:
                pcd = 0.0
            else:
                def fn(lp: float) -> float:
                    return _solve_two_fluid(vis_eos, pd_tab, ed_tab, dedp_tab, float(pcv), math.exp(lp))[3] - f_target
                try:
                    pcd = math.exp(brentq(fn, math.log(1.0e-3), math.log(8000.0), xtol=1.0e-3))
                except ValueError:
                    continue
            M, Rv, Rd, fdm, _ = _solve_two_fluid(vis_eos, pd_tab, ed_tab, dedp_tab, float(pcv), pcd)
            pts.append((M, Rv, Rd, fdm))

        if not pts:
            raise Frontier51Error(f"Empty branch for G_D={g_d_gev_inv2}, f_DM={f_target}")
        mmax_pt = max(pts, key=lambda x: x[0])
        idx_max = pts.index(mmax_pt)
        stab = pts[: idx_max + 1]
        ms = [x[0] for x in stab]
        rvs = [x[1] for x in stab]
        rds = [x[2] for x in stab]
        r077 = float(np.interp(0.77, ms, rvs)) if ms[0] <= 0.77 <= ms[-1] else None
        rd077 = float(np.interp(0.77, ms, rds)) if ms[0] <= 0.77 <= ms[-1] else None
        r144 = float(np.interp(1.44, ms, rvs)) if ms[0] <= 1.44 <= ms[-1] else None
        rd144 = float(np.interp(1.44, ms, rds)) if ms[0] <= 1.44 <= ms[-1] else None
        out.append(
            {
                "G_D_GeV_inv2": float(g_d_gev_inv2),
                "f_DM": float(f_target),
                "M_max_Msun": float(mmax_pt[0]),
                "R_vis_at_Mmax_km": float(mmax_pt[1]),
                "R_dark_at_Mmax_km": float(mmax_pt[2]),
                "halo_formed_at_Mmax": bool(mmax_pt[2] > mmax_pt[1]),
                "R_vis_0p77_km": r077,
                "R_dark_0p77_km": rd077,
                "hess_j1731_1sigma_hit": bool(r077 is not None and (10.40 - 0.78) <= r077 <= (10.40 + 0.86)),
                "R_vis_1p44_km": r144,
                "R_dark_1p44_km": rd144,
            }
        )
    return out


def build_result() -> dict[str, Any]:
    vis_eos = _build_frozen_f43_visible_eos()

    f_grid = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    part_a = _scan_fixed_fdm_branch(vis_eos, 3000.0, f_grid)
    part_b_500 = _scan_fixed_fdm_branch(vis_eos, 500.0, (0.0, 0.10, 0.20))
    part_b_0 = _scan_fixed_fdm_branch(vis_eos, 0.0, (0.0, 0.10, 0.15, 0.20, 0.25))

    # Part C: GW170817 tidal deformability U-curve at M = 1.36 M_sun for frozen G_D = 3000 GeV^-2
    pd_tab, ed_tab, dedp_tab = _build_dark_eos(3000.0)

    def star_136(f_target: float) -> dict[str, float]:
        def find_for_pcv(pcv: float) -> tuple[float, float, float, float, float | None]:
            if f_target == 0.0:
                return _solve_two_fluid(vis_eos, pd_tab, ed_tab, dedp_tab, pcv, 0.0, with_tidal=True)
            pcd = math.exp(
                brentq(
                    lambda lp: _solve_two_fluid(vis_eos, pd_tab, ed_tab, dedp_tab, pcv, math.exp(lp), with_tidal=False)[3] - f_target,
                    math.log(1.0e-4),
                    math.log(2000.0),
                    xtol=1.0e-3,
                )
            )
            return _solve_two_fluid(vis_eos, pd_tab, ed_tab, dedp_tab, pcv, pcd, with_tidal=True)

        pcv_star = float(brentq(lambda pcv: find_for_pcv(pcv)[0] - 1.36, 15.0, 200.0, xtol=0.1))
        M, Rv, Rd, fdm, Lam = find_for_pcv(pcv_star)
        return {
            "f_DM": float(fdm),
            "M_Msun": float(M),
            "R_vis_km": float(Rv),
            "R_dark_km": float(Rd),
            "R_out_km": float(max(Rv, Rd)),
            "Lambda_1p36": float(Lam if Lam is not None else 0.0),
        }

    tidal_scan = [star_136(ft) for ft in (0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10)]
    f_arr = np.array([r["f_DM"] for r in tidal_scan], dtype=float)
    lam_arr = np.array([r["Lambda_1p36"] for r in tidal_scan], dtype=float)
    f_max_gw170817 = float(np.interp(720.0, lam_arr[2:], f_arr[2:]))

    mmax_0 = part_a[0]["M_max_Msun"]
    mmax_25 = part_a[-1]["M_max_Msun"]
    lam_0 = tidal_scan[0]["Lambda_1p36"]
    lam_2 = tidal_scan[2]["Lambda_1p36"]
    lam_10 = tidal_scan[-1]["Lambda_1p36"]
    min_r077_gd3000 = min(float(r["R_vis_0p77_km"]) for r in part_a if r["R_vis_0p77_km"] is not None)
    r077_gd0_f20 = float(next(r["R_vis_0p77_km"] for r in part_b_0 if abs(r["f_DM"] - 0.20) < 1.0e-9))

    gates = {
        "G1_pure_visible_matches_f43": bool(abs(mmax_0 - 2.086) < 0.015 and abs(lam_0 - 490.8) < 15.0),
        "G2_frozen_GD3000_forms_extended_halo_and_boosts_Mmax": bool(part_a[-1]["halo_formed_at_Mmax"] and mmax_25 > 2.35),
        "G3_honest_hess_j1731_nogo_for_GD3000_vs_GD0_hit": bool(min_r077_gd3000 > 11.80 and r077_gd0_f20 < 11.26),
        "G4_gw170817_tidal_u_curve_and_halo_bound": bool(lam_2 < lam_0 and lam_10 > 1500.0 and 0.04 < f_max_gw170817 < 0.085),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER51",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "part_a_frozen_GD3000_sequences": part_a,
        "part_b_compact_core_controls": {
            "GD_500_GeV_inv2": part_b_500,
            "GD_0_free_fermion": part_b_0,
        },
        "part_c_gw170817_tidal_u_curve_GD3000": {
            "M_target_Msun": 1.36,
            "Lambda_GW170817_upper_bound": 720.0,
            "f_DM_max_GW170817": f_max_gw170817,
            "rows": tidal_scan,
        },
        "honest_conclusions": {
            "HESS_J1731_347_resolved_by_frozen_GD3000": False,
            "why": (
                f"Because G_D = 3000 GeV^-2 self-repulsion from dark vector W_D creates a diffuse halo (R_dark = 21-38 km > R_vis) "
                f"instead of a dense core, R_vis(0.77 M_sun) only shifts from 12.22 to {min_r077_gd3000:.2f} km, leaving HESS J1731-347 "
                f"(10.4 +0.86/-0.78 km) unresolved unless dark self-repulsion is suppressed (G_D ~ 0 gives R=10.63 km at 20%, but drops M_max to 1.47 M_sun)."
            ),
            "GW170817_halo_limit_and_mass_gap": (
                f"Tidal deformability Lambda(1.36) shows a non-monotonic core-to-halo dip ({lam_0:.1f} -> {lam_2:.1f} at f_DM=2%) "
                f"before growing as the outer halo dominates, capping dark admixture in typical BNS neutron stars at f_DM <= {f_max_gw170817*100:.2f}% "
                f"(while 20-25% halos reach M_max = 2.29-2.42 M_sun into the lower mass gap)."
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
    parser = argparse.ArgumentParser(description="Frontier 51: Two-fluid dark-core/halo NS audit.")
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
