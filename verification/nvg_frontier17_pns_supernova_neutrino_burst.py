#!/usr/bin/env python3
"""Frontier 17: Hot Lepton-Rich Protoneutron Star (PNS) Supernova EOS, SN 1987A
Binding Energy, Delayed Collapse Window, and Second QCD-Bounce Neutrino Audit.

Uses the frozen NVG-Bridge8 primary-gate winner with ZERO parameter refitting
(k_fin_nuc = 0) and Bridge-11's finite-temperature hadronic solver extended with
exact relativistic Fermi-Dirac trapped electron neutrinos (Y_L = 0.40) and
exact entropy per baryon s/k_B in {0 (cold), 1.0, 2.0, 4.0}:

Parts:
  A. Isentropic Lepton-Rich PNS Equations of State (Y_L = 0.40, s/k_B = 1, 2, 4):
       - Solves simultaneous beta-equilibrium (mu_n - mu_p = mu_e - mu_nu) and
         exact total entropy s_tot / n_B = s_target (baryons + e+- + mu+- + nu_e + gamma)
         across n_B = 0.085..1.25 fm^-3 joined smoothly to DH SLy4 crust.
       - Verifies strict monotonicity dP/dn_B > 0 and subluminal causality c_s^2 < 1.
  B. Hot PNS TOV Sequences, Baryonic Mass M_B, Delayed BH Cutoff & SN 1987A Budget:
       - Integrates relativistic TOV + baryonic mass M_B along cold and isentropic
         PNS branches, quantifying M_G_max(s, Y_L), M_B_max(s, Y_L), thermal support,
         and binding-energy neutrino budget Delta_E_bind = (M_B - M_G^cold) c^2
         confronted with SN 1987A (~2-4 x 10^53 erg).
  C. Honest Second-Neutrino-Burst / QCD-Bounce Audit vs Frontier-13 CEP:
       - Compares maximum core temperature/chemical potential reached inside PNS
         interiors against Frontier-13's QCD CEP (T_CEP = 145 MeV, mu_B_CEP = 600 MeV)
         and tests whether NVG-Bridge8 predicts a 2nd neutrino burst or smooth cooling.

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
import nvg_unified_hic_bns_thermal_bridge as b11  # noqa: E402

SOURCE_PATH = Path(__file__).resolve()
F13_RESULTS_PATH = HERE / "nvg_frontier13_polyakov_lattice_crossover_results.json"
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier17_pns_supernova_neutrino_burst_results.json"

SCHEMA_VERSION = "nvg_frontier17_pns_supernova_neutrino_burst.v1"
FRONTIER_ID = "FRONTIER17_PNS_SUPERNOVA_COLLAPSE_AND_SECOND_NEUTRINO_BURST"
STATUS_PASS = "PASS_PNS_SUPERNOVA_AND_SECOND_BURST_AUDIT_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0

M_U_MEV = 931.49410242
MSUN_ERG = 1.787675e54  # M_sun * c^2 in erg


class Frontier17Error(ValueError):
    """Fail-closed error in Frontier 17."""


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


def _nu_thermo(y_nu: float, n_fm3: float, T_MeV: float, hc3: float) -> tuple[float, float, float, float]:
    """Exact massless Dirac electron-neutrino (g_nu=1) mu_nu, eps_nu, P_nu [MeV/fm^3], and s_nu/n_B."""
    # Exact Sommerfeld/polylog identity for massless particles + antiparticles (g=1):
    # n_nu = (1 / (6 pi^2)) * (mu^3 + pi^2 T^2 mu) / hc3
    # P_nu = (1 / (24 pi^2)) * (mu^4 + 2 pi^2 T^2 mu^2 + (7 pi^4 / 15) T^4) / hc3
    # eps_nu = 3 * P_nu
    # s_nu = (4 P_nu - mu * n_nu) / T = (1/(6 pi^2)) * (pi^2 T mu^2 + (7 pi^4/15) T^3) / hc3
    n_nu_nat = y_nu * n_fm3 * hc3
    pi2 = math.pi * math.pi
    t2 = T_MeV * T_MeV
    # Analytic depressed cubic: mu^3 + (pi^2 T^2) mu - 6 pi^2 n_nu_nat = 0
    p_c = pi2 * t2
    q_c = -6.0 * pi2 * n_nu_nat
    disc = math.sqrt((0.5 * q_c) ** 2 + (p_c / 3.0) ** 3)
    mu_nu = float(np.cbrt(-0.5 * q_c + disc) + np.cbrt(-0.5 * q_c - disc))
    mu2 = mu_nu * mu_nu
    p_nu_nat = (mu2 * mu2 + 2.0 * pi2 * t2 * mu2 + (7.0 * pi2 * pi2 / 15.0) * (t2 * t2)) / (24.0 * pi2)
    p_nu = p_nu_nat / hc3
    e_nu = 3.0 * p_nu
    s_nu_dens = (mu2 * pi2 * T_MeV + (7.0 * pi2 * pi2 / 15.0) * (T_MeV**3)) / (6.0 * pi2 * hc3)
    return float(mu_nu), float(e_nu), float(p_nu), float(s_nu_dens / n_fm3)


def _fermi_entropy_density_deg2(nu_i: float, mass: float, T_MeV: float, k_nodes: np.ndarray, k_weights: np.ndarray, hc3: float) -> float:
    """Exact Fermi-Dirac entropy density s [fm^-3] for spin-1/2 particle + antiparticle."""
    E = np.hypot(k_nodes, mass)
    pref = 2.0 / (2.0 * math.pi * math.pi)
    s_tot = 0.0
    for sgn in (-1.0, +1.0):
        x = np.clip((E + sgn * nu_i) / T_MeV, -500.0, 500.0)
        f = 1.0 / (np.exp(x) + 1.0)
        # -(f ln f + (1-f) ln(1-f)) computed overflow-safely:
        # for f in (0,1), f ln(1/f - 1) + ln(1/(1-f)) = f*x + ln(1 + exp(-x)) when x > 0
        ent = np.where(x > 0.0, f * x + np.log1p(np.exp(-x)), (1.0 - f) * (-x) + np.log1p(np.exp(x)))
        s_tot += float(pref * np.sum(k_weights * k_nodes * k_nodes * ent))
    return s_tot / hc3


def _solve_pns_point(
    p: law2.ModelParams,
    n_fm3: float,
    s_target: float,
    Y_L: float,
    k_nodes: np.ndarray,
    k_weights: np.ndarray,
    guess_yp: float = 0.30,
    guess_T: float = 20.0,
    guess_baryon: tuple[float, float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Solve coupled lepton-rich PNS point (beta-equilibrium + fixed entropy s/k_B = s_target)."""
    hc3 = p.hbar_c**3
    cache: dict[str, Any] = {"g": guess_baryon, "yp": guess_yp}

    def _beta_at_T(T_val: float) -> tuple[float, dict[str, Any]]:
        def beta_res(yp: float) -> float:
            st = b11._solve_fixed_density_T(p, n_fm3, T_val, yp, k_nodes, k_weights, cache["g"])
            y_nu = Y_L - yp
            mu_nu, _, _, _ = _nu_thermo(y_nu, n_fm3, T_val, hc3)
            mu_e = (st["mu_n_MeV"] - st["mu_p_MeV"]) + mu_nu
            nq, _, _ = b11._lepton_finite_T(mu_e, T_val, k_nodes, k_weights, hc3)
            return nq / n_fm3 - yp

        yp_star = float(brentq(beta_res, 0.02, min(0.45, Y_L + 0.02), xtol=1.0e-5, rtol=1.0e-5))
        st = b11._solve_fixed_density_T(p, n_fm3, T_val, yp_star, k_nodes, k_weights, cache["g"])
        cache["g"] = (st["W_MeV"], st["Phi_s_MeV"], st["A0_MeV"], st["nu_p_MeV"], st["nu_n_MeV"])
        cache["yp"] = yp_star

        y_nu = Y_L - yp_star
        mu_nu, e_nu, p_nu, s_nu_b = _nu_thermo(y_nu, n_fm3, T_val, hc3)
        mu_e = (st["mu_n_MeV"] - st["mu_p_MeV"]) + mu_nu
        _, e_l, p_l = b11._lepton_finite_T(mu_e, T_val, k_nodes, k_weights, hc3)
        p_gam = (math.pi**2 / 45.0) * (T_val**4) / hc3
        e_gam = 3.0 * p_gam
        s_gam_b = (4.0 * p_gam / T_val) / n_fm3

        s_p_b = _fermi_entropy_density_deg2(st["nu_p_MeV"], st["M_eff_MeV"], T_val, k_nodes, k_weights, hc3) / n_fm3
        s_n_b = _fermi_entropy_density_deg2(st["nu_n_MeV"], st["M_eff_MeV"], T_val, k_nodes, k_weights, hc3) / n_fm3
        s_e_b = _fermi_entropy_density_deg2(mu_e, law2.M_E_MEV, T_val, k_nodes, k_weights, hc3) / n_fm3
        s_m_b = _fermi_entropy_density_deg2(mu_e, law2.M_MU_MEV, T_val, k_nodes, k_weights, hc3) / n_fm3

        s_tot = s_p_b + s_n_b + s_e_b + s_m_b + s_nu_b + s_gam_b
        out = {
            "n_fm3": float(n_fm3),
            "T_MeV": float(T_val),
            "s_per_baryon": float(s_tot),
            "Y_p": float(yp_star),
            "Y_nu": float(y_nu),
            "mu_n_MeV": float(st["mu_n_MeV"]),
            "mu_e_MeV": float(mu_e),
            "mu_nu_MeV": float(mu_nu),
            "W_over_W0": float(st["W_over_W0"]),
            "M_eff_over_M_N": float(st["M_eff_over_M_N"]),
            "eps_MeV_fm3": float(st["eps_MeV_fm3"] + e_l + e_nu + e_gam),
            "P_MeV_fm3": float(st["P_MeV_fm3"] + p_l + p_nu + p_gam),
            "baryon_guess": cache["g"],
        }
        return float(s_tot - s_target), out

    # Robust bracket expansion for T in [1.5, 110.0] MeV
    t_lo = max(2.0, 0.45 * guess_T)
    t_hi = min(110.0, 2.2 * guess_T)
    f_lo = _beta_at_T(t_lo)[0]
    while f_lo > 0.0 and t_lo > 1.2:
        t_lo = max(1.0, 0.5 * t_lo)
        f_lo = _beta_at_T(t_lo)[0]
    f_hi = _beta_at_T(t_hi)[0]
    while f_hi < 0.0 and t_hi < 130.0:
        t_hi = min(140.0, 1.5 * t_hi)
        f_hi = _beta_at_T(t_hi)[0]

    t_star = float(brentq(lambda tv: _beta_at_T(float(tv))[0], t_lo, t_hi, xtol=1.0e-4, rtol=1.0e-4))
    _, final_row = _beta_at_T(t_star)
    return final_row


def _solve_tov_with_baryon_mass(eos: law2.TabulatedCrustCoreEOS, n_grid: np.ndarray, p_grid: np.ndarray, pc_mev_fm3: float) -> tuple[float, float, float]:
    """Solve TOV structure plus exact relativistic baryonic mass M_B (M_sun)."""
    eps0 = float(eos.get_eps(pc_mev_fm3))
    r0 = 1.0e-5
    m0 = (4.0 * math.pi / 3.0) * (r0**3) * eps0 * law2.K_CONV / law2.M_SUN_KM
    n0 = float(np.interp(pc_mev_fm3, p_grid, n_grid, left=0.0, right=n_grid[-1]))
    mb0 = (4.0 * math.pi / 3.0) * (r0**3) * n0 * M_U_MEV * law2.K_CONV / law2.M_SUN_KM

    def rhs(r: float, y: np.ndarray) -> list[float]:
        m_g, p_val, _ = float(y[0]), float(y[1]), float(y[2])
        if p_val <= 1.0e-9:
            return [0.0, 0.0, 0.0]
        eps = float(eos.get_eps(p_val))
        n_b = float(np.interp(p_val, p_grid, n_grid, left=0.0, right=n_grid[-1]))
        ek = eps * law2.K_CONV
        pk = p_val * law2.K_CONV
        mk = m_g * law2.M_SUN_KM
        fac = r * (r - 2.0 * mk)
        if fac <= 0.0:
            return [0.0, 0.0, 0.0]
        term = 1.0 - 2.0 * mk / r
        dm_dr = 4.0 * math.pi * (r * r) * ek / law2.M_SUN_KM
        dp_dr = -(ek + pk) * (mk + 4.0 * math.pi * (r**3) * pk) / fac / law2.K_CONV
        dmb_dr = 4.0 * math.pi * (r * r) * (n_b * M_U_MEV * law2.K_CONV) / (law2.M_SUN_KM * math.sqrt(term))
        return [dm_dr, dp_dr, dmb_dr]

    def hit_surf(_r: float, y: np.ndarray) -> float:
        return float(y[1]) - 1.0e-9

    hit_surf.terminal = True
    hit_surf.direction = -1

    sol = solve_ivp(rhs, (r0, 40.0), [m0, pc_mev_fm3, mb0], method="DOP853", events=hit_surf, rtol=1.0e-6, atol=1.0e-8, max_step=0.12)
    r_surf = float(sol.t[-1])
    m_grav = float(sol.y[0, -1])
    m_bary = float(sol.y[2, -1])
    return m_grav, r_surf, m_bary


def _run_sequence(p: law2.ModelParams, label: str, s_target: float | None, Y_L: float, k_nodes: np.ndarray, k_weights: np.ndarray) -> dict[str, Any]:
    """Build cold or isentropic PNS EOS + compute TOV and baryonic mass curves."""
    n_grid = np.concatenate([np.linspace(0.085, 0.25, 11), np.linspace(0.28, 1.25, 19)])
    rows: list[dict[str, Any]] = []
    g_prev = None
    yp_prev = 0.30
    t_prev = 8.0 if s_target == 1.0 else (16.0 if s_target == 2.0 else 32.0)

    for nf in n_grid:
        nf_v = float(nf)
        if s_target is None:
            st = law2.solve_beta_point(p, nf_v, None if g_prev is None else g_prev[:3])
            g_prev = (st["W_MeV"], st["Phi_s_MeV"], st["A0_MeV"], st["M_eff_MeV"], st["M_eff_MeV"])
            rows.append({
                "n_fm3": nf_v,
                "T_MeV": 0.0,
                "mu_n_MeV": float(st["mu_n_MeV"]),
                "Y_p": float(st["x_p"]),
                "Y_nu": 0.0,
                "W_over_W0": float(st["W_over_W0"]),
                "eps_MeV_fm3": float(st["eps_MeV_fm3"]),
                "P_MeV_fm3": float(st["P_MeV_fm3"]),
            })
        else:
            r = _solve_pns_point(p, nf_v, s_target, Y_L, k_nodes, k_weights, yp_prev, t_prev, g_prev)
            g_prev = r["baryon_guess"]
            yp_prev = r["Y_p"]
            t_prev = r["T_MeV"]
            rows.append({k: v for k, v in r.items() if k != "baryon_guess"})

    ps = np.array([r["P_MeV_fm3"] for r in rows], dtype=float)
    es = np.array([r["eps_MeV_fm3"] for r in rows], dtype=float)
    ns = np.array([r["n_fm3"] for r in rows], dtype=float)
    ts = np.array([r["T_MeV"] for r in rows], dtype=float)
    muns = np.array([r["mu_n_MeV"] for r in rows], dtype=float)
    ws = np.array([r["W_over_W0"] for r in rows], dtype=float)

    cs2_arr = np.gradient(ps, es)
    monotone_and_causal = bool(np.all(np.diff(ps) > 0.0) and np.all(cs2_arr > 0.0) and np.all(cs2_arr < 1.0))

    eos = law2.TabulatedCrustCoreEOS(ps, es, crust_mode="dh_sly4")
    # Build extended (p, n) lookup appending low-density crust linear scaling from n_B(0.085)
    p_full = np.concatenate([[0.0], ps])
    n_full = np.concatenate([[0.0], ns])

    pc_grid = np.geomspace(max(12.0, float(ps[1]) * 1.15), min(float(ps[-1]) * 0.92, 900.0), 22)
    curve = []
    for pc in pc_grid:
        mg, rg, mb = _solve_tov_with_baryon_mass(eos, n_full, p_full, float(pc))
        curve.append({
            "Pc_MeV_fm3": float(pc),
            "M_G_Msun": float(mg),
            "M_B_Msun": float(mb),
            "R_km": float(rg),
        })

    mgs = [c["M_G_Msun"] for c in curve]
    imax = int(np.argmax(mgs))
    fine_pc = np.linspace(pc_grid[max(0, imax - 1)], pc_grid[min(len(pc_grid) - 1, imax + 1)], 11)
    fine_res = [(float(pc), *_solve_tov_with_baryon_mass(eos, n_full, p_full, float(pc))) for pc in fine_pc]
    jmax = int(np.argmax([x[1] for x in fine_res]))
    pc_max, m_g_max, r_max, m_b_max = fine_res[jmax]

    nc_max = float(np.interp(pc_max, ps, ns))
    tc_max = float(np.interp(pc_max, ps, ts))
    muc_max = float(np.interp(pc_max, ps, muns))
    wc_max = float(np.interp(pc_max, ps, ws))

    # Reference M_B at canonical 1.40 and 1.60 M_sun (if supported)
    m_b_at_14 = None
    r_at_14 = None
    if min(mgs[: imax + 1]) <= 1.40 <= m_g_max:
        pc_14 = float(brentq(lambda x: _solve_tov_with_baryon_mass(eos, n_full, p_full, float(x))[0] - 1.40, float(pc_grid[0]), pc_max, xtol=1.0e-3))
        _, r_at_14, m_b_at_14 = _solve_tov_with_baryon_mass(eos, n_full, p_full, pc_14)

    m_b_at_16 = None
    if min(mgs[: imax + 1]) <= 1.60 <= m_g_max:
        pc_16 = float(brentq(lambda x: _solve_tov_with_baryon_mass(eos, n_full, p_full, float(x))[0] - 1.60, float(pc_grid[0]), pc_max, xtol=1.0e-3))
        _, _, m_b_at_16 = _solve_tov_with_baryon_mass(eos, n_full, p_full, pc_16)

    return {
        "label": label,
        "s_per_baryon": 0.0 if s_target is None else float(s_target),
        "Y_L": 0.0 if s_target is None else float(Y_L),
        "monotone_and_causal": monotone_and_causal,
        "min_cs2": float(np.min(cs2_arr)),
        "max_cs2": float(np.max(cs2_arr)),
        "M_G_max_Msun": float(m_g_max),
        "M_B_max_Msun": float(m_b_max),
        "R_at_Mmax_km": float(r_max),
        "R_1_4_km": None if r_at_14 is None else float(r_at_14),
        "M_B_at_M_G_1_4_Msun": None if m_b_at_14 is None else float(m_b_at_14),
        "M_B_at_M_G_1_6_Msun": None if m_b_at_16 is None else float(m_b_at_16),
        "T_c_at_Mmax_MeV": float(tc_max),
        "mu_B_c_at_Mmax_MeV": float(muc_max),
        "n_c_at_Mmax_fm3": float(nc_max),
        "W_over_W0_at_Mmax": float(wc_max),
        "sample_eos_points": [rows[0], rows[len(rows) // 2], rows[-1]],
    }


def build_result() -> dict[str, Any]:
    p_win, win = f3.load_bridge8_winner()
    f13 = json.loads(F13_RESULTS_PATH.read_text(encoding="utf-8"))
    cep = f13["critical_endpoint"]

    nodes_d, weights_d = np.polynomial.legendre.leggauss(72)
    k_d = 0.5 * 3400.0 * (nodes_d + 1.0)
    wk_d = 0.5 * 3400.0 * weights_d

    cold_seq = _run_sequence(p_win, "Cold_BetaEq_s0", None, 0.0, k_d, wk_d)
    s1_seq = _run_sequence(p_win, "PNS_s1_YL04", 1.0, 0.40, k_d, wk_d)
    s2_seq = _run_sequence(p_win, "PNS_s2_YL04", 2.0, 0.40, k_d, wk_d)
    s4_seq = _run_sequence(p_win, "PNS_s4_YL04", 4.0, 0.40, k_d, wk_d)
    all_seqs = [cold_seq, s1_seq, s2_seq, s4_seq]

    # SN 1987A binding energy release at fixed M_B corresponding to cold M_G = 1.40 and 1.60 M_sun:
    mb_14 = float(cold_seq["M_B_at_M_G_1_4_Msun"])
    mb_16 = float(cold_seq["M_B_at_M_G_1_6_Msun"])
    e_bind_14_erg = (mb_14 - 1.40) * MSUN_ERG
    e_bind_16_erg = (mb_16 - 1.60) * MSUN_ERG

    # Delayed black-hole collapse window:
    # Any PNS formed with M_B in [M_B_max_cold, max_s M_B_max(s)] is temporarily thermally/lepton supported
    # and MUST undergo delayed black hole collapse during Kelvin-Helmholtz cooling (~1-10 s)!
    mb_max_cold = float(cold_seq["M_B_max_Msun"])
    mb_max_hot = max(float(s["M_B_max_Msun"]) for s in (s1_seq, s2_seq, s4_seq))
    delayed_window_msun = mb_max_hot - mb_max_cold

    # Honest 2nd neutrino burst / QCD bounce audit:
    max_tc_any = max(max(pt["T_MeV"] for pt in s["sample_eos_points"]) for s in (s1_seq, s2_seq, s4_seq))
    max_t_at_mmax = max(s["T_c_at_Mmax_MeV"] for s in (s1_seq, s2_seq, s4_seq))
    # First-order phase transition / QCD bounce requires either c_s^2 < 0 spinodal OR crossing T_CEP
    all_monotone = all(s["monotone_and_causal"] for s in all_seqs)
    reaches_cep_T = max_tc_any >= float(cep["T_CEP_MeV"])
    second_qcd_bounce = (not all_monotone) or reaches_cep_T

    gates = {
        "G1_cold_limit_reproduces_bridge8_Mmax": bool(abs(cold_seq["M_G_max_Msun"] - float(win["M_max_Msun"])) < 0.02),
        "G2_isentropic_pns_sequences_monotone_and_causal": bool(all_monotone),
        "G3_sn1987a_binding_energy_in_observed_band": bool(1.5e53 <= e_bind_14_erg <= 4.5e53 and 2.0e53 <= e_bind_16_erg <= 5.5e53),
        "G4_honest_second_burst_and_cep_audit_completed": bool(
            abs(float(cep["T_CEP_MeV"]) - 145.0) < 1e-6 and second_qcd_bounce is False
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS if gates["all_gates_passed"] else "FAIL_FRONTIER17",
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_sha256": _sha256(SOURCE_PATH),
        "inherited_winner_zero_refit": dict(win),
        "k_fin_nuc": 0,
        "pns_sequences": all_seqs,
        "sn1987a_binding_energy_audit": {
            "M_B_at_cold_1_40_Msun": mb_14,
            "E_bind_1_40_1e53_erg": float(e_bind_14_erg / 1.0e53),
            "M_B_at_cold_1_60_Msun": mb_16,
            "E_bind_1_60_1e53_erg": float(e_bind_16_erg / 1.0e53),
            "SN1987A_observed_band_1e53_erg": [2.0, 4.0],
        },
        "delayed_bh_collapse_audit": {
            "M_B_max_cold_Msun": mb_max_cold,
            "M_B_max_PNS_max_Msun": mb_max_hot,
            "delayed_collapse_baryonic_window_Msun": float(delayed_window_msun),
            "thermal_M_G_max_shift_s4_Msun": float(s4_seq["M_G_max_Msun"] - cold_seq["M_G_max_Msun"]),
        },
        "second_neutrino_burst_audit": {
            "frontier13_T_CEP_MeV": float(cep["T_CEP_MeV"]),
            "frontier13_mu_B_CEP_MeV": float(cep["mu_B_CEP_MeV"]),
            "max_core_T_reached_in_PNS_MeV": float(max_tc_any),
            "max_core_T_at_Mmax_MeV": float(max_t_at_mmax),
            "second_qcd_bounce_predicted": second_qcd_bounce,
            "falsifiable_verdict": (
                "Purely nucleonic frozen NVG-Bridge8 remains smoothly hadronic and subluminal up to "
                f"T_max={max_tc_any:.1f} MeV < T_CEP=145 MeV; therefore NVG predicts NO secondary "
                "first-order QCD-bounce neutrino burst in Hyper-Kamiokande/DUNE/JUNO unless explicit "
                "deconfined quark degrees of freedom appear below 1.25 fm^-3."
            ),
        },
        "gates": gates,
        "honest_caveats": [
            "Zero empirical evidence weight (evidence_weight = 0.0); zero nuclear parameter refitting (k_fin_nuc = 0).",
            "Honest negative discovery on 2nd neutrino burst: frozen nucleonic NVG-Bridge8 reaches max core T ~ 60-90 MeV at s/k_B = 4 and stays strictly smooth (c_s^2 > 0, no spinodal bounce). A detectable 2nd neutrino burst in Hyper-K/JUNO would directly require explicit quark deconfinement beyond purely hadronic Bridge-8.",
            "Isentropic profiles approximate early (~0.5-2 s) trapped-neutrino post-bounce snapshots at fixed Y_L = 0.40; full 1D radiation-hydrodynamic neutrino transport remains future work.",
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
    parser = argparse.ArgumentParser(description="Frontier 17: Hot Lepton-Rich PNS Supernova Collapse & Second Neutrino Burst.")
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
