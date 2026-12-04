#!/usr/bin/env python3
"""Causal audit of NVG baby universes (research_notes/.../causal/).

Independent re-derivation (no import of the author's Frontier-15 code) of:
  1. NVG scales rho_c = U_W(0), ell_NVG, gamma_QCD; Blau-Guendelman-Guth (BGG) thin-wall
     threshold from the junction beta_D - beta_S = kappa R; same-object check vs Hayward.
  2. Sign of eps_in / eps_out along the wall, location vs horizons, Kruskal logic, proper times.
  3. Energy conditions of the Hayward source (sympy Einstein tensor), wall surface stresses,
     cuscuton null-energy sign.
  4. Shell WKB (Farhi-Guth-Guven) under-barrier exponent, validated on Coleman's flat thin wall.

Writes partial JSON files after each part (container may restart).
Run: cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 .venv-research/bin/python -B \
     research_notes/session_2026_12_baby_universes/causal/causal_baby_universe_audit.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

OUT = Path(__file__).resolve().parent

# ---------------- frozen inputs (same numbers as the repo, typed in independently) -------------
W0 = 859.0                 # MeV
LAM = 1.05                 # lambda_W
HBARC = 197.3269804        # MeV fm
G_MEV = 6.70883e-45        # G/(hbar c) in MeV^-2  (= 1/M_Pl^2)
MSUN_KM = 1.476625038      # G M_sun / c^2 in km
C_KM_S = 299792.458
L_P_M = 1.616255e-35
MEV_J = 1.602176634e-13
FM_OVER_C_S = 1.0e-15 / 299792458.0
H0_KM_S_MPC = 67.4
MPC_KM = 3.0856775814913673e19
T_CMB_K = 2.7255
T_H_MAX_F22_K = 1.839e-8   # Frontier 22 Davies-point maximum Hawking temperature (repo JSON)

MASSES = (2.0, 10.0, 1.0e6)


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# =============================== PART 1: scales and BGG threshold ===============================
def part1_scales() -> dict:
    rho = (LAM / 4.0) * W0**4                                   # MeV^4
    ell_inv = math.sqrt(8.0 * math.pi / 3.0 * G_MEV * rho)      # MeV
    ell_km = HBARC / ell_inv * 1.0e-18
    sigma = math.sqrt(2.0 * LAM) / 3.0 * W0**3                  # MeV^3, int_0^W0 sqrt(2U) dW
    gamma = 2.0 * math.pi * G_MEV * sigma / ell_inv             # = 2 pi G sigma ell (c=hbar=1)
    sigma_over_rho_fm = sigma / rho * HBARC
    sigma_SI = sigma / HBARC**2 * MEV_J * 1.0e30                # J/m^2
    kappa_SI = 4.0 * math.pi * 6.67430e-11 * sigma_SI / (299792458.0**4)  # 1/m
    m_tach = math.sqrt(LAM) * W0                                # |U''(0)|^(1/2), U=(lam/4)(W^2-W0^2)^2
    t_tach_s = HBARC / m_tach * FM_OVER_C_S
    t_ell_s = ell_km / C_KM_S
    n_log = math.log(2.0 * math.pi * W0 / ell_inv)              # roll from dS-fluctuation amplitude H/2pi
    S_dS = math.pi * (ell_km * 1.0e3 / L_P_M) ** 2
    return {
        "rho_c_MeV4": rho,
        "ell_NVG_km": ell_km,
        "ell_over_c_s": t_ell_s,
        "M_crit_Hayward_Msun": (3.0 * math.sqrt(3.0) / 4.0) * ell_km / MSUN_KM,
        "M_baby_gamma0_Msun_equals_ell_over_2G": 0.5 * ell_km / MSUN_KM,
        "mass_of_ball_radius_ell_at_rho_c_Msun": (4.0 * math.pi / 3.0) * (3.0 / (8.0 * math.pi * ell_km**2)) * ell_km**3 / MSUN_KM,
        "sigma_wall_MeV3": sigma,
        "sigma_wall_J_per_m2": sigma_SI,
        "kappa_4piGsigma_per_m": kappa_SI,
        "gamma_QCD": gamma,
        "gamma_check_kappa_ell_over_2": kappa_SI * ell_km * 1e3 / 2.0,
        "sigma_over_rho_c_fm": sigma_over_rho_fm,
        "gamma_check_0p75_sigma_over_rho_ell": 0.75 * sigma_over_rho_fm / (ell_km * 1.0e18),
        "wall_mass_over_vacuum_mass_at_R_ell_equals_4gamma": 4.0 * gamma,
        "W_tachyon_mass_MeV_at_W0_is_0": m_tach,
        "W_tachyon_time_1_over_m_s": t_tach_s,
        "W_roll_time_from_dS_fluctuation_s": n_log * t_tach_s,
        "W_roll_log_factor": n_log,
        "efolds_of_baby_before_W_rolls": n_log * t_tach_s / t_ell_s,
        "S_dS_core_pi_ell2_over_lP2": S_dS,
    }


def beta_D(x, Mt, g):
    return (2 * Mt - x**3 * (1 - 4 * g * g)) / (4 * g * x * x)


def beta_S(x, Mt, g):
    return (2 * Mt - x**3 * (1 + 4 * g * g)) / (4 * g * x * x)


def h_fun(x, Mt, g):
    """xdot^2 + 1 = x^2 + beta_D^2  (ell = 1 units); forbidden where h < 1."""
    return x * x + beta_D(x, Mt, g) ** 2


def bgg_threshold_mp(g, dps=90):
    """Independent root-find of M_tilde_c(gamma): min_x h(x) = 1, mpmath."""
    with mp.workdps(dps):
        g = mp.mpf(g)

        def xstar(Mt):
            x0 = (2 * Mt / (1 - 4 * g * g)) ** (mp.mpf(1) / 3) if g < mp.mpf("0.5") else (2 * Mt) ** (mp.mpf(1) / 3)
            dh = lambda x: 2 * x + 2 * beta_D(x, Mt, g) * ((-4 * Mt / x**3 - (1 - 4 * g * g)) / (4 * g))
            return mp.findroot(dh, x0, tol=mp.mpf(10) ** (-dps + 10))

        F = lambda Mt: h_fun(xstar(Mt), Mt, g) - 1
        Mt_c = mp.findroot(F, (mp.mpf("0.2"), mp.mpf("0.5")), solver="secant", tol=mp.mpf(10) ** (-dps + 15))
        xs = xstar(Mt_c)
        z = xs / (2 * Mt_c) ** (mp.mpf(1) / 3)
        g_min = h_fun(xs, Mt_c, g) / (2 * Mt_c) ** (mp.mpf(2) / 3)
        return {
            "gamma": float(g),
            "M_tilde_c": float(Mt_c),
            "one_minus_2Mtc": float(1 - 2 * Mt_c),
            "x_star": float(xs),
            "z_star": float(z),
            "g_min": float(g_min),
            "g_min_minus_1": float(g_min - 1),
            "small_gamma_prediction_8g2_over_9": float(8 * g * g / 9),
            "M_tilde_from_half_gmin_pow_m1p5": float(mp.mpf("0.5") * g_min ** (-mp.mpf(3) / 2)),
        }


def part1_threshold(sc: dict) -> dict:
    gq = sc["gamma_QCD"]
    rows = [bgg_threshold_mp(g) for g in (gq, 1e-10, 1e-4, 0.01, 0.05, 0.25, 0.5, 1.0)]
    author = {0.01: 0.4999333451832539, 0.05: 0.49834071064486685, 0.25: 0.4625241966748599,
              0.5: 0.3849001794597506, 1.0: 0.2562428503645038}
    comp = []
    for r in rows:
        if r["gamma"] in author:
            comp.append({"gamma": r["gamma"], "mine": r["M_tilde_c"], "author": author[r["gamma"]],
                         "rel_diff": abs(r["M_tilde_c"] / author[r["gamma"]] - 1)})
    # algebraic identities of the re-derived junction (spot check, mp)
    with mp.workdps(40):
        x, Mt, g = mp.mpf("1.37"), mp.mpf("1.34"), mp.mpf("0.21")
        id1 = beta_D(x, Mt, g) - beta_S(x, Mt, g) - 2 * g * x
        id2 = (beta_D(x, Mt, g) ** 2 + x * x) - (beta_S(x, Mt, g) ** 2 + 2 * Mt / x)
        # author's g(z) vs my V: V = -(2Mt)^(2/3) g_author(z)
        z = x / (2 * Mt) ** (mp.mpf(1) / 3)
        g_auth = z * z + ((1 - z**3) + 4 * g * g * z**3) ** 2 / (16 * g * g * z**4)
        id3 = h_fun(x, Mt, g) - (2 * Mt) ** (mp.mpf(2) / 3) * g_auth
    th_q = rows[0]
    out = {
        "threshold_rows": rows,
        "comparison_with_author_scan": comp,
        "identities": {"betaD_minus_betaS_minus_kappaR": float(id1),
                       "same_xdot2_from_both_sides": float(id2),
                       "my_V_equals_minus_2Mt_pow_2_3_times_author_g": float(id3)},
        "exact_gamma_half": {"mine": rows[6]["M_tilde_c"], "analytic_2_over_3sqrt3": 2 / (3 * math.sqrt(3))},
        "M_tilde_baby_QCD": th_q["M_tilde_c"],
        "M_baby_QCD_Msun": th_q["M_tilde_c"] * sc["ell_NVG_km"] / MSUN_KM,
        "M_baby_over_M_crit_Hayward": th_q["M_tilde_c"] / (3 * math.sqrt(3) / 4),
        "r_s_at_threshold_over_ell": 2 * th_q["M_tilde_c"],
    }
    return out


# ============================ PART 2: same-object check, Hayward ==============================
def hayward_f(r, M, ell):
    return 1.0 - 2.0 * M * r * r / (r**3 + 2.0 * M * ell * ell)


def hayward_fp(r, M, ell):
    d = r**3 + 2.0 * M * ell * ell
    return -(4.0 * M * r * d - 2.0 * M * r * r * 3.0 * r * r) / (d * d)


def hayward_horizons(M, ell):
    roots = np.roots([1.0, -2.0 * M, 0.0, 2.0 * M * ell * ell])
    rr = sorted(float(z.real) for z in roots if abs(z.imag) < 1e-9 * max(1.0, abs(z.real)) and z.real > 0)
    if len(rr) < 2:
        return None, None
    # polish
    rm = brentq(lambda r: hayward_f(r, M, ell), rr[0] * 0.999, min(rr[0] * 1.001, 0.5 * (rr[0] + rr[1])), xtol=1e-14) if rr[1] > rr[0] * 1.002 else rr[0]
    rp = brentq(lambda r: hayward_f(r, M, ell), max(rr[1] * 0.999, 0.5 * (rr[0] + rr[1])), rr[1] * 1.001, xtol=1e-14) if rr[1] > rr[0] * 1.002 else rr[1]
    return rm, rp


def part2_same_object(sc: dict) -> dict:
    ell = 1.0
    # Hayward horizon threshold: min_r f = 0
    def fmin(Mt):
        res = minimize_scalar(lambda r: hayward_f(r, Mt, ell), bounds=(1e-6, 10 * Mt + 10), method="bounded",
                              options={"xatol": 1e-13})
        return res.fun
    Mt_H = brentq(fmin, 1.0, 2.0, xtol=1e-14)
    rows = []
    for Msun in MASSES:
        Mt = Msun * MSUN_KM / sc["ell_NVG_km"]
        r0 = (2 * Mt) ** (1 / 3)                      # ell units: transition/match radius
        fS_r0 = 1 - 2 * Mt / r0
        fH_r0 = hayward_f(r0, Mt, ell)
        rs = 2 * Mt
        rows.append({
            "M_Msun": Msun, "M_tilde": Mt,
            "r_s_km": rs * sc["ell_NVG_km"], "r0_match_km": r0 * sc["ell_NVG_km"], "ell_km": sc["ell_NVG_km"],
            "order_ell_lt_r0_lt_rs": bool(1 < r0 < rs),
            "f_Schw_at_r0": fS_r0, "f_Hayward_at_r0": fH_r0, "f_dS_at_r0": 1 - r0 * r0,
            "Hayward_minus_Schw_at_r0": fH_r0 - fS_r0,
            "Hayward_minus_Schw_at_rs": hayward_f(rs, Mt, ell) - 0.0,
        })
    # static sigma=0 shell at r0 (sharp-profile analogue of the Hayward core), surface pressure p>0
    def static_shell(Mt):
        r0 = (2 * Mt) ** (1 / 3)
        F = 1 - r0 * r0
        if F <= 0:
            return {"M_tilde": Mt, "exists_static": False, "reason": "r0 inside r_s (matching sphere trapped)"}
        p_geo = 3 * Mt / (8 * math.pi * r0 * r0 * math.sqrt(F))   # units 1/(G ell)
        return {"M_tilde": Mt, "exists_static": True, "surface_energy": 0.0, "surface_pressure_G_ell": p_geo,
                "NEC_sigma_plus_p": p_geo, "DEC_sigma_ge_abs_p": False}
    # FMM spacelike layer at r0 inside r_s: S_thth = (1/8pi) 3M/(r0^2 sqrt|f|) * (1/r0^2)*h_thth -> sign only
    def fmm_layer(Mt):
        r0 = (2 * Mt) ** (1 / 3)
        F = 1 - r0 * r0
        if F >= 0:
            return {"M_tilde": Mt, "spacelike_layer_possible": False}
        S_tt_mixed = 3 * Mt / (8 * math.pi * r0 * r0 * math.sqrt(-F))   # S^theta_theta, units 1/(G ell)
        return {"M_tilde": Mt, "spacelike_layer_possible": True, "S_theta_theta_mixed": S_tt_mixed,
                "S_tt": 0.0, "NEC_for_radial_null": "T_kk=0", "NEC_for_tangential_null": "T_kk>0"}
    return {
        "Hayward_horizon_threshold_M_tilde_numeric": Mt_H,
        "Hayward_horizon_threshold_analytic_3sqrt3_over_4": 3 * math.sqrt(3) / 4,
        "sharp_profile_horizon_threshold_M_tilde": 0.5,
        "sharp_profile_note": "f_sharp = 1-r^2/ell^2 (r<r0), 1-2M/r (r>r0) is continuous at r0=(2M ell^2)^(1/3); min f = 1-(2M~)^(2/3) -> horizon iff M~>=1/2 = BGG gamma->0 threshold",
        "rows": rows,
        "static_shell_examples": [static_shell(m) for m in (0.25, 0.45, 0.49)],
        "fmm_layer_examples": [fmm_layer(m) for m in (0.6, rows[0]["M_tilde"], rows[1]["M_tilde"])],
    }


# ====================== PART 3: energy conditions (Hayward, wall, cuscuton) ====================
def part3_energy_conditions(sc: dict) -> dict:
    t, r, th, ph = sp.symbols("t r theta phi", real=True)
    M, l = sp.symbols("M ell", positive=True)
    f = 1 - 2 * M * r**2 / (r**3 + 2 * M * l**2)
    coords = (t, r, th, ph)
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th) ** 2)
    ginv = g.inv()
    n = 4
    Gam = [[[sp.simplify(sum(ginv[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b]) - sp.diff(g[b, c], coords[d])) for d in range(n)) / 2)
             for c in range(n)] for b in range(n)] for a in range(n)]
    def ricci(b, c):
        return sp.simplify(sum(sp.diff(Gam[a][b][c], coords[a]) - sp.diff(Gam[a][b][a], coords[c])
                               + sum(Gam[a][a][d] * Gam[d][b][c] - Gam[a][c][d] * Gam[d][b][a] for d in range(n)) for a in range(n)))
    Ric = sp.Matrix(4, 4, lambda b, c: ricci(b, c))
    Rs = sp.simplify(sum(ginv[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
    Gmix = sp.simplify(ginv * (Ric - Rs * g / 2))          # G^a_b
    eps = sp.simplify(-Gmix[0, 0] / (8 * sp.pi))
    Pr = sp.simplify(Gmix[1, 1] / (8 * sp.pi))
    Pt = sp.simplify(Gmix[2, 2] / (8 * sp.pi))
    q = r**3 / (2 * M * l**2)
    eps0 = 3 / (8 * sp.pi * l**2)
    chk = {
        "eps_minus_eps0_over_(1+q)^2": sp.simplify(eps - eps0 / (1 + q) ** 2) == 0,
        "Pr_plus_eps": sp.simplify(Pr + eps) == 0,
        "Pt_minus_eps(2q-1)/(1+q)": sp.simplify(Pt - eps * (2 * q - 1) / (1 + q)) == 0,
        "eps_plus_Pt_equals_3q_eps/(1+q)": sp.simplify(eps + Pt - 3 * q * eps / (1 + q)) == 0,
    }
    # radial null geodesics: g_tt g_rr = -1 => r affine => R_kk = 0
    Rkk = sp.simplify(Ric[0, 0] / f + Ric[1, 1] * f)       # k = (1/f, 1, 0, 0) (E=1)
    chk["R_kk_radial_null_is_zero"] = sp.simplify(Rkk) == 0
    # cuscuton NEC: L=-sqrt(2X)-V, T_kk = L_X (k.dPsi)^2
    X = sp.symbols("X", positive=True)
    LX = sp.diff(-sp.sqrt(2 * X), X)
    chk["cuscuton_L_X"] = str(sp.simplify(LX))
    xr = sp.symbols("x", positive=True)
    # homogeneous: rho_tot+P_tot = (rho+P)(1-2x) ; violation x>1/2 ; Hayward eps/eps0 = 1/(1+q)^2 > 1/2 <=> q < sqrt2-1
    q_nec = math.sqrt(2) - 1
    # scan: is the x>1/2 zone ever outside r_+ for M >= M_crit ?
    ell = 1.0
    Mt_grid = np.concatenate([np.linspace(3 * math.sqrt(3) / 4 * (1 + 1e-9), 3, 400), np.logspace(math.log10(3), 9, 400)])
    worst = 0.0
    for Mt in Mt_grid:
        rm, rp = hayward_horizons(Mt, ell)
        if rp is None:
            continue
        r_nec = (2 * Mt * q_nec) ** (1 / 3)
        worst = max(worst, r_nec / rp)
    radii = []
    for Msun in MASSES:
        Mt = Msun * MSUN_KM / sc["ell_NVG_km"]
        rm, rp = hayward_horizons(Mt, ell)
        L = sc["ell_NVG_km"]
        radii.append({
            "M_Msun": Msun, "r_minus_km": rm * L if rm else None, "r_plus_km": rp * L if rp else None,
            "r_SEC_violation_inside_km_q_half": (Mt) ** (1 / 3) * L,
            "r_DEC_violation_outside_km_q_2": (4 * Mt) ** (1 / 3) * L,
            "r_cuscuton_total_NEC_violation_inside_km_q_sqrt2m1": (2 * Mt * q_nec) ** (1 / 3) * L,
            "q_at_r_plus": rp**3 / (2 * Mt) if rp else None,
            "eps_over_rho_c_at_r_plus": 1 / (1 + rp**3 / (2 * Mt)) ** 2 if rp else None,
        })
    return {
        "hayward_sympy_checks": {k: (bool(v) if isinstance(v, (bool, np.bool_)) or v in (True, False) else v) for k, v in chk.items()},
        "hayward_conditions": {
            "NEC_radial": "eps + P_r = 0 identically (saturated, never violated)",
            "NEC_tangential": "eps + P_t = 3 q eps/(1+q) >= 0 (zero only at r=0)",
            "WEC": "holds everywhere (eps>0 plus NEC)",
            "SEC": "eps+P_r+2P_t = 2 P_t: violated for q<1/2, i.e. r < (M ell^2)^(1/3)",
            "DEC": "|P_t|<=eps only for q<=2, violated for r > (4 M ell^2)^(1/3) (incl. r_+ for M>M_crit)",
            "same_inside_horizons": "T^t_t = T^r_r so the (t,r) block is boost invariant: the same values hold in the trapped region",
        },
        "radii_table": radii,
        "max_over_M_ge_Mcrit_of_r_cuscNEC_over_r_plus": worst,
        "bgg_wall": {
            "S_ab": "-sigma h_ab (domain wall), sigma>0",
            "surface_energy": "+sigma > 0",
            "surface_pressure": "-sigma < 0",
            "NEC": "sigma + p = 0 (saturated)", "WEC": "holds", "DEC": "holds (sigma = |p|)",
            "SEC": "violated (T - 1/2 T g contracted with u gives -sigma/2)",
            "eps_out_minus_one_needs_NEC_violation": False,
        },
        "cuscuton": {
            "L": "-sqrt(2X) - V(Psi), signature +---, timelike grad Psi",
            "T_kk": "L_X (k.dPsi)^2 = -(k.dPsi)^2/sqrt(2X) < 0 for EVERY null k (k.dPsi != 0 when dPsi is timelike)",
            "homogeneous_rho_plus_P_cuscuton": "-Psi_dot = -2x(rho+P)",
            "homogeneous_total": "(rho+P)(1-2x), x = rho/rho_c: violated only for x>1/2",
            "max_effective_energy_F_max": "rho_c/4 at x=1/2: the completion never produces an effective dS core of density rho_c",
            "x_half_zone_in_Hayward_variables": "eps/eps0 > 1/2 <=> q < sqrt(2)-1 = 0.4142",
        },
    }


# =================== PART 4: causal timing (Schwarzschild / FMM / Hayward) ======================
def tau_T_region(f, r_lo, r_hi, E):
    """Proper time between r_hi and r_lo along radial geodesic with energy E: dtau = dr/sqrt(E^2 - f)."""
    val, err = quad(lambda r: 1.0 / math.sqrt(max(E * E - f(r), 1e-300)), r_lo, r_hi, limit=400, epsabs=0, epsrel=1e-11)
    return val


def part4_causal(sc: dict) -> dict:
    L = sc["ell_NVG_km"]
    gq = sc["gamma_QCD"]
    rows = []
    for Msun in MASSES:
        Mkm = Msun * MSUN_KM
        rs = 2 * Mkm
        r0 = (rs * L * L) ** (1 / 3)
        fS = lambda r: 1 - rs / r
        # Schwarzschild controls
        tau_E1_0 = tau_T_region(fS, 1e-12 * rs, rs, 1.0)
        tau_E0_0 = tau_T_region(fS, 1e-12 * rs, rs, 0.0)
        tau_E1_r0 = tau_T_region(fS, r0, rs, 1.0)
        tau_E0_r0 = tau_T_region(fS, r0, rs, 0.0)
        # Hayward
        Mt = Mkm / L
        rm, rp = hayward_horizons(Mkm, L)
        fH = lambda r: hayward_f(r, Mkm, L)
        if rp is not None:
            tauH_E1 = tau_T_region(fH, rm, rp, 1.0)
            tauH_E0 = tau_T_region(fH, rm * (1 + 1e-13), rp * (1 - 1e-13), 0.0)
            kap_m = abs(hayward_fp(rm, Mkm, L)) / 2.0     # 1/km
            kap_p = abs(hayward_fp(rp, Mkm, L)) / 2.0
        # BGG wall: signs and speeds (gamma_QCD, mpmath)
        with mp.workdps(60):
            g = mp.mpf(gq)
            Mtm = mp.mpf(Mt)
            x0 = (2 * Mtm) ** (mp.mpf(1) / 3)
            xS0 = (2 * Mtm / (1 + 4 * g * g)) ** (mp.mpf(1) / 3)
            xD0 = (2 * Mtm / (1 - 4 * g * g)) ** (mp.mpf(1) / 3)
            xdot = lambda x: mp.sqrt(h_fun(x, Mtm, g) - 1)
            gmin = 1 + 8 * g * g / 9
            xdot2_min = (2 * Mtm) ** (mp.mpf(2) / 3) * gmin - 1
            samples = {}
            for lab, xx in (("0.5_r0", x0 / 2), ("r0", x0), ("0.5(r0+rs)", (x0 + 2 * Mtm) / 2), ("2_rs", 4 * Mtm)):
                samples[lab] = {"x_over_ell": float(xx), "dR_dtau": float(xdot(xx)),
                                "eps_out": int(mp.sign(beta_S(xx, Mtm, g))), "eps_in": int(mp.sign(beta_D(xx, Mtm, g))),
                                "in_Schw_T_region": bool(xx < 2 * Mtm), "in_dS_T_region": bool(xx > 1)}
            # wall proper time from R=0 to r_s, split around x0
            w = 1e4 * g * x0
            tau_wall = mp.quad(lambda x: 1 / xdot(x), [mp.mpf(10) ** -30, x0 - w, x0 - g * x0, x0, x0 + g * x0, x0 + w, 2 * Mtm])
        rows.append({
            "M_Msun": Msun, "M_tilde": Mt, "r_s_km": rs, "r0_km": r0, "ell_km": L,
            "schw_tau_horizon_to_r0_E1_s": tau_E1_r0 / C_KM_S,
            "schw_tau_horizon_to_r0_max_s": tau_E0_r0 / C_KM_S,
            "schw_tau_horizon_to_bridge_pinch_r0_E1_s": tau_E1_0 / C_KM_S,
            "schw_tau_horizon_to_bridge_pinch_max_s": tau_E0_0 / C_KM_S,
            "control_4GM_over_3c3_s": 4 * Mkm / 3 / C_KM_S, "control_pi_GM_over_c3_s": math.pi * Mkm / C_KM_S,
            "hayward_r_minus_km": rm, "hayward_r_plus_km": rp,
            "hayward_tau_rplus_to_rminus_E1_s": tauH_E1 / C_KM_S if rp else None,
            "hayward_tau_rplus_to_rminus_max_s": tauH_E0 / C_KM_S if rp else None,
            "hayward_core_note": "inside r_- the core is a static dS patch: an E=1 geodesic only approaches r=0 asymptotically (dS repulsion); no expanding T-region dS exists",
            "hayward_r0_is_trapped": bool(hayward_f(r0, Mkm, L) < 0),
            "hayward_f_at_r0": hayward_f(r0, Mkm, L),
            "hayward_kappa_minus_inv_s": (1 / kap_m) / C_KM_S if rp else None,
            "hayward_kappa_plus_inv_s": (1 / kap_p) / C_KM_S if rp else None,
            "hayward_mass_inflation_efolds_per_second_exterior": kap_m * C_KM_S if rp else None,
            "bgg_eps_out_flip_x": float(xS0), "bgg_eps_in_flip_x": float(xD0),
            "bgg_flip_gap_x": float(xD0 - xS0),
            "bgg_flip_inside_Schw_horizon": bool(xS0 < 2 * Mtm), "bgg_flip_outside_dS_horizon": bool(xS0 > 1),
            "bgg_min_xdot2_along_trajectory": float(xdot2_min), "bgg_unbounded_no_turning_point": bool(xdot2_min > 0),
            "bgg_wall_samples": samples,
            "bgg_wall_proper_time_R0_to_rs_s": float(tau_wall) * L / C_KM_S,
        })
    t_H_s = MPC_KM / H0_KM_S_MPC
    return {"rows": rows, "Hubble_time_s": t_H_s,
            "T_H_max_NVG_K_Frontier22": T_H_MAX_F22_K, "T_CMB_K": T_CMB_K,
            "horizon_persists": "Hayward evaporation freezes at M_crit (Frontier 22); T_H <= 1.84e-8 K << T_CMB, so the horizon never disappears"}


# ============================ PART 5: shell WKB / FGG exponent =================================
def wkb_B(beta_in, beta_out, h, R1, R2, Rfac=1.0):
    """B = 2 Im int P dR, P=(R/G)[artanh(Rdot/beta_out)-artanh(Rdot/beta_in)], Rdot = i y,
    y = sqrt(1 - h) where h = xdot^2 + 1 ... here pass y(R) directly through h(R)=y^2."""
    def integ(R):
        y2 = h(R)
        if y2 <= 0:
            return 0.0
        y = math.sqrt(y2)
        return R * (math.atan2(y, beta_out(R)) - math.atan2(y, beta_in(R)))
    val, err = quad(integ, R1, R2, limit=400, epsabs=0, epsrel=1e-10)
    return 2.0 * Rfac * val


def part5_fgg(sc: dict) -> dict:
    # --- validation: Coleman flat thin wall (true vacuum Minkowski inside, false-vacuum dS outside), G=1
    vals = []
    for eps_v in (1e-4, 1e-6, 1e-8):
        sig = eps_v / 3.0                         # Coleman radius R0 = 3 sigma/eps = 1
        chi2 = 8 * math.pi * eps_v / 3
        kap = 4 * math.pi * sig
        bi = lambda R: (chi2 / kap + kap) * R / 2           # Minkowski side
        bo = lambda R: (chi2 / kap - kap) * R / 2           # dS side
        y2 = lambda R: 1 - bi(R) ** 2                        # -Rdot^2
        R2 = 2 / (chi2 / kap + kap)
        B = wkb_B(bi, bo, y2, 0.0, R2)
        B_col = 27 * math.pi**2 * sig**4 / (2 * eps_v**3)
        vals.append({"eps": eps_v, "chi_R0": math.sqrt(chi2), "B_shell_WKB": abs(B), "B_Coleman": B_col,
                     "ratio": abs(B) / B_col})
    # --- FGG geometry (ell=1, G=1): in = dS, out = Schwarzschild, below threshold M~<1/2
    fgg = []
    for g in (3e-2, 1e-2, 1e-3):
        for Mt in (0.25, 0.45):
            bD = lambda x: beta_D(x, Mt, g)
            bS = lambda x: beta_S(x, Mt, g)
            y2 = lambda x: 1 - h_fun(x, Mt, g)
            x0 = (2 * Mt) ** (1 / 3)
            # forbidden interval around x0
            lo, hi = x0 * max(0.5, 1 - 50 * g), x0 * (1 + min(50 * g, 0.5))
            xm = minimize_scalar(lambda x: h_fun(x, Mt, g), bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-15}).x
            x1 = brentq(lambda x: h_fun(x, Mt, g) - 1, lo, xm, xtol=1e-16)
            x2 = brentq(lambda x: h_fun(x, Mt, g) - 1, xm, hi, xtol=1e-16)
            B = abs(wkb_B(bD, bS, y2, x1, x2))
            B_an = 8 * math.pi / 3 * g * g * x0 * x0
            fgg.append({"gamma": g, "M_tilde": Mt, "x1": x1, "x2": x2, "B_wall_over_(ell^2/G)": B,
                        "analytic_8pi_3_g2_x0^2": B_an, "ratio": B / B_an,
                        "eps_out_flips_inside_barrier": bool(beta_S(x1, Mt, g) > 0 > beta_S(x2, Mt, g))})
    ell2_over_G = (sc["ell_NVG_km"] * 1e3 / L_P_M) ** 2
    gq = sc["gamma_QCD"]
    t_H = MPC_KM / H0_KM_S_MPC
    attempts = t_H / sc["ell_over_c_s"]
    nvg = []
    for Mt in (0.1, 0.25, 0.45, 0.4999):
        x0 = (2 * Mt) ** (1 / 3)
        B = 8 * math.pi / 3 * gq**2 * x0**2 * ell2_over_G
        nvg.append({"M_tilde": Mt, "M_Msun": Mt * sc["ell_NVG_km"] / MSUN_KM, "B_wall": B,
                    "log10_rate_per_object_per_Hubble_time": math.log10(attempts) - B / math.log(10)})
    S_dS = sc["S_dS_core_pi_ell2_over_lP2"]
    return {
        "validation_coleman_flat_limit": vals,
        "fgg_moderate_gamma_numeric_vs_analytic": fgg,
        "ell2_over_G_hbar1": ell2_over_G,
        "nvg_gamma_QCD_B_wall": nvg,
        "B_wall_max_at_threshold": 8 * math.pi / 3 * gq**2 * ell2_over_G,
        "literature_small_M_limit_B_equals_S_dS": S_dS,
        "log10_rate_with_B_S_dS": math.log10(attempts) - S_dS / math.log(10),
        "attempt_frequency_c_over_ell_times_t_H": attempts,
        "Hubble_time_s": t_H,
    }


def main() -> None:
    sc = part1_scales()
    dump("partial_part1_scales.json", sc)
    th = part1_threshold(sc)
    dump("partial_part1_threshold.json", th)
    so = part2_same_object(sc)
    dump("partial_part2_same_object.json", so)
    cz = part4_causal(sc)
    dump("partial_part4_causal.json", cz)
    fg = part5_fgg(sc)
    dump("partial_part5_fgg.json", fg)
    ec = part3_energy_conditions(sc)
    dump("partial_part3_energy_conditions.json", ec)
    dump("computed_results.json", {"scales": sc, "threshold": th, "same_object": so, "causal": cz,
                                   "fgg": fg, "energy_conditions": ec})
    print("done")


if __name__ == "__main__":
    main()
