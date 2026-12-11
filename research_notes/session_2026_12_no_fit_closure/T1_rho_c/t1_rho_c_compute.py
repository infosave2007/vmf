#!/usr/bin/env python3
"""T1: one rho_c from the bound NVG action.

Implements the method declared in declared.json (M1-M5, M7). Writes t1_results.json.
Own code; reads nothing from verification/ except the action contract text (for the record).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
mp.mp.dps = 40

# ---------------- fixed inputs (declared.json) ----------------
W0 = 859.0
LAM = 1.05
M_N = 938.918
M_OMEGA = 782.6
Q_PHI = M_OMEGA / W0
G_OMEGA = 10.12
HBARC = 197.3269804          # MeV fm
G_SI = 6.6743e-11
C_SI = 299792458.0
MSUN = 1.98841e30
MEV_J = 1.602176634e-13
N0 = 0.16                    # fm^-3, used only as an illustration in C4

R_G_SUN_KM = G_SI * MSUN / C_SI**2 / 1e3   # GM_sun/c^2 in km


def mev4_to_si(rho_mev4: float) -> float:
    """MeV^4 (natural units) -> J/m^3."""
    return rho_mev4 / HBARC**3 * MEV_J * 1e45


def ell_km(rho_mev4: float) -> float:
    rho = mev4_to_si(rho_mev4)
    return math.sqrt(3.0 * C_SI**4 / (8.0 * math.pi * G_SI * rho)) / 1e3


# ---------------- M1: stress tensor from the action, homogeneous static states -------------
def m1_symbolic() -> dict:
    W, W0s, lam = sp.symbols("W W0 lambda", positive=True)
    U = lam * (W**2 - W0s**2) ** 2 / 4
    # generic inverse metric components for the variation (4x4 symmetric symbols)
    gi = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"gi{min(i,j)}{max(i,j)}"))
    dW = sp.symbols("d0:4")  # partial_mu W (left symbolic, set to zero for homogeneous static)
    L = sp.Rational(1, 2) * sum(gi[i, j] * dW[i] * dW[j] for i in range(4) for j in range(4)) - U
    eta = sp.diag(1, -1, -1, -1)
    # T_mu nu = 2 dL/dg^{mu nu} - g_mu nu L   (sqrt(-g) variation included)
    T = sp.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            sym = gi[i, j]
            dL = sp.diff(L, sym)
            if i != j:
                dL = dL / 2  # symmetric pair counted twice
            T[i, j] = 2 * dL - eta[i, j] * L
    subs = {gi[i, j]: eta[i, j] for i in range(4) for j in range(4)}
    subs.update({d: 0 for d in dW})
    Th = T.subs(subs)
    rho = sp.simplify(Th[0, 0])
    p = sp.simplify(Th[1, 1])
    stationary = sp.solve(sp.diff(U, W), W)
    stationary = sorted(set(stationary + [sp.Integer(0)]), key=lambda s: float(s.subs({W0s: 1})))
    states = []
    for s in stationary:
        rho_s = sp.simplify(rho.subs(W, s))
        p_s = sp.simplify(p.subs(W, s))
        curv = sp.simplify(sp.diff(U, W, 2).subs(W, s))
        states.append({
            "W": str(s), "rho": str(rho_s), "p": str(p_s),
            "w_minus_minus1": str(sp.simplify(p_s + rho_s)),
            "U_second_derivative": str(curv),
            "rho_numeric_MeV4": float(rho_s.subs({W0s: W0, lam: LAM})),
        })
    # static radial scalar identities (C5): T^t_t, T^r_r, T^th_th for W(r) in metric
    # ds^2 = f dt^2 - dr^2/h - r^2 dOmega^2 ; kinetic term (1/2) g^rr W'^2 = -(1/2) h W'^2
    h, Wp = sp.symbols("h Wprime", positive=True)
    Lr = -sp.Rational(1, 2) * h * Wp**2 - U
    rho_r = -Lr + 0                       # T^t_t = -L (no time derivative)
    pr = -(-h * Wp**2 - Lr)               # p_r = -T^r_r, T^r_r = g^rr W'^2 - L
    pt = -(-Lr)                           # p_t = -T^th_th = L
    return {
        "rho_homogeneous": str(rho), "p_homogeneous": str(p),
        "stationary_points_of_U": [str(s) for s in stationary],
        "homogeneous_static_states": states,
        "static_radial_identities": {
            "rho_plus_p_r": str(sp.simplify(rho_r + pr)),
            "rho_plus_p_t": str(sp.simplify(rho_r + pt)),
        },
    }


# ---------------- vector/baryon sector at fixed n_B (C4) ----------------
def m4_baryon_loading() -> dict:
    UW0 = LAM * W0**4 / 4
    nB = N0 * HBARC**3  # MeV^3
    out = []
    for y in [1.0, 0.5, 0.2, 0.1, 0.05, 0.01, 1e-3]:
        Wv = y * W0
        e_vec = G_OMEGA**2 * nB**2 / (2 * Q_PHI**2 * Wv**2)
        out.append({"W_over_W0": y, "E_vector_over_UW0_at_n0": e_vec / UW0})
    # W at which vector energy at n0 equals U_W(0)
    y_eq = math.sqrt(G_OMEGA**2 * nB**2 / (2 * Q_PHI**2 * UW0)) / W0
    return {"n_B_fm3": N0, "rows": out, "W_over_W0_where_E_vec_equals_UW0": y_eq,
            "limit_W_to_0": "infinite for any n_B > 0 (E ~ W^-2)"}


# ---------------- rotating Hayward (Bambi-Modesto) ----------------
def amax_of_mu(mu: float) -> float:
    """a_* max with a horizon, for ell/M = mu (geometric units, M = 1)."""
    def neg(r):
        m = r**3 / (r**3 + 2.0 * mu**2)
        return -(2.0 * m * r - r * r)
    res = minimize_scalar(neg, bounds=(1e-6, 2.0), method="bounded", options={"xatol": 1e-13})
    val = -res.fun
    if val <= 0:
        return 0.0
    return min(1.0, math.sqrt(val))


MU_CRIT_STATIC = 4.0 / (3.0 * math.sqrt(3.0))  # ell/M at a=0 (M_crit = 3 sqrt3/4 ell)


def mu_max_for_spin(a_star: float) -> float:
    """Largest ell/M that still allows a horizon at spin a_star."""
    return brentq(lambda mu: amax_of_mu(mu) - a_star, 1e-6, MU_CRIT_STATIC * (1 - 1e-12), xtol=1e-14)


def consequences(rho_mev4: float, label: str) -> dict:
    l = ell_km(rho_mev4)
    l_geom_msun = l / R_G_SUN_KM
    m_crit = (3.0 * math.sqrt(3.0) / 4.0) * l_geom_msun
    m_baby = 0.5 * l_geom_msun
    gq = {"g61.75_QGP_uds_plus_leptons": 61.75, "g47.5_QGP_uds_only": 47.5}
    tmax = {k: (30.0 * rho_mev4 / (math.pi**2 * g)) ** 0.25 for k, g in gq.items()}
    masses = [2.6, 3.0, 5.4, 8.0, 12.4, 21.2, 30.0, 62.0]
    amax = {f"{m}": amax_of_mu(l_geom_msun / m) for m in masses}
    spins = {"Cyg_X-1": (21.2, 0.9985), "GRS_1915+105": (12.4, 0.98)}
    spin_tests = {}
    for name, (m, a) in spins.items():
        mu_lim = mu_max_for_spin(a)
        spin_tests[name] = {
            "M_Msun": m, "a_obs_lower": a,
            "a_max_model": amax_of_mu(l_geom_msun / m),
            "horizon_allowed": amax_of_mu(l_geom_msun / m) >= a,
            "M_min_for_this_spin_Msun": l_geom_msun / mu_lim,
        }
    return {
        "label": label, "rho_c_MeV4": rho_mev4, "rho_c_MeV_fm3": rho_mev4 / HBARC**3,
        "rho_c_g_cm3": mev4_to_si(rho_mev4) / C_SI**2 / 1e3,
        "rho_c_quarter_root_MeV": rho_mev4 ** 0.25,
        "ell_km": l, "ell_over_c_s": l * 1e3 / C_SI,
        "M_crit_Hayward_Msun": m_crit, "M_baby_sharp_core_Msun": m_baby,
        "T_max_MeV": tmax, "a_max_by_mass_Msun": amax, "spin_tests": spin_tests,
    }


def spin_bounds_on_rho() -> dict:
    """rho_c lower bounds implied by measured spins (Kerr-inferred spins; caveat)."""
    out = {}
    for name, (m, a) in {"Cyg_X-1": (21.2, 0.9985), "GRS_1915+105": (12.4, 0.98)}.items():
        mu_lim = mu_max_for_spin(a)
        l_max_km = mu_lim * m * R_G_SUN_KM
        rho_min_si = 3.0 * C_SI**4 / (8.0 * math.pi * G_SI * (l_max_km * 1e3) ** 2)
        rho_min_mev4 = rho_min_si / (MEV_J * 1e45) * HBARC**3
        out[name] = {"ell_max_km": l_max_km, "rho_c_min_MeV4": rho_min_mev4,
                     "rho_c_min_over_UW0": rho_min_mev4 / (LAM * W0**4 / 4),
                     "rho_c_min_over_W0_4": rho_min_mev4 / W0**4}
    return out


def ms_variant() -> dict:
    """Migdal-Shifman U_MS = E[x^4(4 ln x - 1) + 1], E fixed by U''(W0) = 2 lambda W0^2."""
    x, E = sp.symbols("x E", positive=True)
    Ums = E * (x**4 * (4 * sp.log(x) - 1) + 1)
    d2 = sp.simplify(sp.diff(Ums, x, 2).subs(x, 1))  # in units W0^-2 * W0^... -> 16E
    E_sol = sp.solve(sp.Eq(d2, 2 * sp.Symbol("lam") * 1), E)[0]  # U''(x=1)/W0^2 = 2 lam W0^2 -> E = lam W0^4/8
    lim_d2_at0 = sp.limit(sp.diff(Ums, x, 2), x, 0, "+")
    return {"U_MS_second_derivative_at_x1_over_E": str(d2),
            "E_vac_from_curvature_match": f"{E_sol} * W0^4",
            "U_MS(0)_MeV4": LAM * W0**4 / 8,
            "U_MS''(0)": str(lim_d2_at0),
            "U_MS'(x) sign on (0,1)": "16 E x^3 ln x < 0 -> W=0 is still a maximum",
            "in_bound_action": False}


def main() -> None:
    UW0 = LAM * W0**4 / 4
    m_tach = math.sqrt(LAM) * W0
    tau = 6.582119569e-22 / m_tach  # s  (hbar / |m|)
    sym = m1_symbolic()
    cons = {
        "U_W(0)=lambda W0^4/4": consequences(UW0, "U_W(0)"),
        "W0^4 (legacy, kappa_g=4/lambda)": consequences(W0**4, "W0^4"),
        "U_MS(0)=lambda W0^4/8 (not in bound action)": consequences(LAM * W0**4 / 8, "U_MS(0)"),
        "rho_c,density=0.375 MeV/fm^3 (superseded branch)": consequences(0.375 * HBARC**3, "rho_c,density"),
    }
    l_uw = cons["U_W(0)=lambda W0^4/4"]["ell_km"]
    t_dyn = l_uw * 1e3 / C_SI
    H = C_SI / (l_uw * 1e3)  # 1/s  (de Sitter H = c/ell)
    hbarH_MeV = 6.582119569e-22 * H
    growth = -1.5 * hbarH_MeV + math.sqrt(2.25 * hbarH_MeV**2 + m_tach**2)
    c1 = {
        "U_W(0)": {"value_MeV4": UW0, "equals_T00_of_exact_solution": True, "solution": "W=0, A=0, n_B=0"},
        "W0^4": {"value_MeV4": W0**4, "ratio_to_U_W(0)": W0**4 / UW0, "equals_T00_of_exact_solution": False,
                 "note": "equals U_W(0) only if lambda = 4; kappa_g = 4/lambda = 80/21 has no term in the action"},
        "U_MS(0)": {"value_MeV4": LAM * W0**4 / 8, "equals_T00_of_exact_solution": False,
                    "note": "needs a different potential (trace-anomaly dilaton), not the bound quartic"},
        "cuscuton_rho_c": {"equals_T00_of_exact_solution": False,
                           "note": "no cuscuton in the bound action; covariant_bounce_completion_audit.py states rho_c is a new INPUT"},
        "rho_c,density": {"value_MeV_fm3": 0.375, "equals_T00_of_exact_solution": False,
                          "note": "from the old phase-chemical-potential branch; contract: vacuum phase frequency is not an observable, density W->0 is a no-go"},
    }
    de_sitter_states = [s for s in sym["homogeneous_static_states"]
                        if s["w_minus_minus1"] == "0" and abs(s["rho_numeric_MeV4"]) > 0]
    c3 = {"U''(0)_MeV2": -LAM * W0**2, "m_tach_MeV": m_tach, "tau_efold_s": tau,
          "growth_rate_in_dS_MeV": growth, "H_core_hbar_MeV": hbarH_MeV,
          "t_dyn_ell_over_c_s": t_dyn, "tau_over_t_dyn": tau / t_dyn, "pass": tau >= t_dyn}
    c4 = m4_baryon_loading()
    c5 = sym["static_radial_identities"]
    # reproduction checks
    repro = {
        "ell_UW0_km": l_uw,
        "M_crit_UW0_Msun": cons["U_W(0)=lambda W0^4/4"]["M_crit_Hayward_Msun"],
        "ell_W04_km": cons["W0^4 (legacy, kappa_g=4/lambda)"]["ell_km"],
        "a_max_UW0": [cons["U_W(0)=lambda W0^4/4"]["a_max_by_mass_Msun"][k] for k in ("5.4", "12.4", "21.2")],
    }
    repro_pass = (abs(repro["ell_UW0_km"] - 2.2017) <= 5e-4 and abs(repro["M_crit_UW0_Msun"] - 1.937) <= 1e-3
                  and abs(repro["ell_W04_km"] - 1.128) <= 1e-3
                  and all(abs(a - b) <= 2e-3 for a, b in zip(repro["a_max_UW0"], [0.876, 0.973, 0.990])))
    verdict = {
        "C1": {"U_W(0)": True, "W0^4": False, "U_MS(0)": False, "cuscuton": False, "rho_c,density": False},
        "C2_count_de_Sitter_states_rho_ne_0": len(de_sitter_states),
        "C2": len(de_sitter_states) == 1,
        "C3": c3["pass"], "C4": False, "C5": False, "C6": False,
        "overall": "UNIQUE_VALUE_NO_CORE",
    }
    res = {"inputs": {"W0": W0, "lambda": LAM, "M_N": M_N, "m_omega": M_OMEGA, "q_phi": Q_PHI,
                      "g_omega": G_OMEGA, "hbar_c": HBARC, "R_g_sun_km": R_G_SUN_KM},
           "M1_symbolic": sym, "C1_candidates": c1, "C3_stability": c3, "C4_baryon_loading": c4,
           "C5_identities": c5, "MS_variant": ms_variant(), "consequences": cons,
           "spin_bounds_on_rho_c": spin_bounds_on_rho(),
           "reproduction": {"values": repro, "pass": repro_pass}, "verdict": verdict}
    (HERE / "t1_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({"repro": res["reproduction"], "verdict": verdict, "c3": c3,
                      "spin_bounds": res["spin_bounds_on_rho_c"]}, indent=1, default=str))
    for k, v in cons.items():
        print(k, {kk: v[kk] for kk in ("rho_c_MeV_fm3", "ell_km", "M_crit_Hayward_Msun", "M_baby_sharp_core_Msun", "T_max_MeV")})
        print("   a_max", {m: round(a, 4) for m, a in v["a_max_by_mass_Msun"].items()})
        print("   spin", v["spin_tests"])


if __name__ == "__main__":
    main()
