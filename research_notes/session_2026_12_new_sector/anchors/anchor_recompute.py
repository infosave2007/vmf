#!/usr/bin/env python3
"""ANCHOR MAP cross-checks (declared.json written first).

R1  parameter-free numbers from (W0, lambda) only
R2  gate hierarchy: ell^4 K and ell^2/r^2 at Earth ... core; x = eps/rho_c along TW99 beta equilibrium
R3  nuclear-side bridge gap: EiBI apparent-fluid pressure shift (kappa = -1/rho_c) against the required pattern of T4
R4  Hayward inner horizon surface gravities (own, unverified)
Nothing outside this directory is written.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
VER = Path("/home/user/vmf/verification")
sys.dont_write_bytecode = True
sys.path.insert(0, str(VER))

# ---- constants (CODATA 2018) ----
G = 6.67430e-11
C = 299792458.0
HBARC = 197.3269804          # MeV fm
HBAR_MEV_S = 6.582119569e-22
MEV_J = 1.602176634e-13
GM_SUN = 1.32712440018e20
M_SUN = GM_SUN / G
RG_SUN_KM = GM_SUN / C ** 2 / 1e3       # 1.4766 km

W0, LAM, M_N, M_OM, G_OM = 859.0, 1.05, 939.0, 782.6, 10.12


def r1_numbers():
    rho_c = LAM * W0 ** 4 / 4.0                       # MeV^4
    rho_c_fm = rho_c / HBARC ** 3                     # MeV/fm^3
    rho_mass = rho_c_fm * MEV_J * 1e45 / C ** 2       # kg/m^3
    ell = math.sqrt(3 * C ** 2 / (8 * math.pi * G * rho_mass)) / 1e3   # km
    kmax = 1.5 / ell                                  # 3c/(2 ell) in 1/km (c = 1)
    m_crit = 3 * math.sqrt(3) / 4 * ell / RG_SUN_KM
    m_baby = 0.5 * ell / RG_SUN_KM
    m_min_qos = 8 / (3 * math.sqrt(3)) * ell / RG_SUN_KM
    tmax = {str(g): (30 * rho_c / (math.pi ** 2 * g)) ** 0.25 for g in (47.5, 61.75, 106.75)}
    m_tach = math.sqrt(LAM) * W0
    tau = HBAR_MEV_S / m_tach
    t_ell = ell * 1e3 / C
    q_phi = M_OM / W0
    g_s = M_N / W0
    zeta = {str(g): 6 * q_phi ** 4 / (LAM * g ** 4) for g in (10.12, 13.29)}
    n0 = 0.16 * HBARC ** 3
    cv = G_OM ** 2 / M_OM ** 2
    vec_over_rhoc = cv * n0 ** 2 / 2 / rho_c
    # W where vector energy C n0^2/(2 y^2) equals U_W(0)
    y_eq = math.sqrt(vec_over_rhoc)
    # EiBI kappa: 8 pi G |kappa| rho_c / c^4 = 1 -> |kappa| = ell^2/3 (km^2); kappa_A = c^2/rho_mass
    kappa_km2 = ell ** 2 / 3
    kappa_A = C ** 2 / rho_mass
    H_U = math.sqrt(8 * math.pi * G * rho_mass / 3)   # 1/s
    return {
        "rho_c_MeV4": rho_c, "rho_c_MeV_fm3": rho_c_fm, "rho_c_kg_m3": rho_mass, "rho_c_quarter_root_MeV": rho_c ** 0.25,
        "W0^4/rho_c": W0 ** 4 / rho_c, "lambda_W0^4_over_rho_c": LAM * W0 ** 4 / rho_c,
        "ell_km": ell, "K_max_per_km": kmax, "M_crit_Msun": m_crit, "M_baby_Msun": m_baby,
        "M_min_qOS_Msun": m_min_qos, "M_min_qOS/M_crit": m_min_qos / m_crit,
        "T_max_MeV_by_gstar": tmax, "m_tachyon_MeV": m_tach, "tau_tachyon_s": tau, "ell_over_c_s": t_ell,
        "tau/(ell/c)": tau / t_ell, "hbar_H_MeV": HBAR_MEV_S * H_U, "bounce_duration_1/H_max_us": 2 * t_ell * 1e6,
        "q_phi": q_phi, "g_s": g_s, "zeta_eq_by_g": zeta,
        "vector_energy_n0_over_rho_c(g=10.12,n0=0.16)": vec_over_rhoc, "W/W0_where_vector_equals_rho_c": y_eq,
        "EiBI_kappa_km2": kappa_km2, "EiBI_kappa_A_m5_kg_s2": kappa_A,
    }


def a_max(M_msun, ell_km):
    """Kerr-Hayward horizon threshold: Delta = r^2 - 2 m(r) r + a^2, m = M r^3/(r^3 + 2 M ell^2), units M = 1."""
    L = ell_km / (M_msun * RG_SUN_KM)
    f = lambda r: r * r - 2 * r ** 4 / (r ** 3 + 2 * L * L)
    res = minimize_scalar(f, bounds=(1e-3, 3.0), method="bounded", options={"xatol": 1e-13})
    v = -res.fun
    return math.sqrt(v) if v > 0 else float("nan")


def hayward_horizons(M_msun, ell_km):
    M = M_msun * RG_SUN_KM
    L = ell_km
    f = lambda r: 1 - 2 * M * r * r / (r ** 3 + 2 * M * L * L)
    df = lambda r: (f(r * (1 + 1e-7)) - f(r * (1 - 1e-7))) / (2e-7 * r)
    # minimum of f at r^3 = 4 M L^2
    rm = (4 * M * L * L) ** (1 / 3)
    if f(rm) >= 0:
        return None
    r_in = brentq(f, 1e-6 * L, rm, xtol=1e-14, rtol=1e-14)
    r_out = brentq(f, rm, 4 * M, xtol=1e-14, rtol=1e-14)
    # analytic derivative
    dfa = lambda r: -2 * M * (2 * r * (r ** 3 + 2 * M * L * L) - 3 * r ** 4) / (r ** 3 + 2 * M * L * L) ** 2
    kin, kout = abs(dfa(r_in)) / 2, abs(dfa(r_out)) / 2
    rho_in = 1.0 / (1 + r_in ** 3 / (2 * M * L * L))    # rho(r)/rho_c for Hayward: rho = rho_c /(1 + r^3/(2 M L^2))^2 -> use sqrt
    return {"M_Msun": M_msun, "r_plus_km": r_out, "r_minus_km": r_in, "kappa_plus_per_ell": kout * L, "kappa_minus_per_ell": kin * L,
            "kappa_minus/kappa_plus": kin / kout, "efold_1/kappa_minus_us": (1 / kin) * 1e3 / C * 1e6,
            "rho(r_minus)/rho_c": rho_in ** 2, "check_dfa_vs_fd": abs(dfa(r_out) - df(r_out)) / abs(dfa(r_out))}


def r2_gates(ell_km, rho_c_fm):
    L = ell_km * 1e3
    bodies = [
        ("Earth surface", 3.986004418e14, 6.371e6),
        ("GP-B orbit (642 km)", 3.986004418e14, 7.013e6),
        ("LAGEOS-II orbit", 3.986004418e14, 1.2163e7),
        ("Moon orbit (LLR)", 3.986004418e14, 3.844e8),
        ("Sun surface (Cassini impact)", GM_SUN, 6.957e8),
        ("Mercury orbit", GM_SUN, 5.79e10),
        ("white dwarf 0.6 Msun surface", 0.6 * GM_SUN, 8.9e6),
        ("neutron star 1.4 Msun, R = 12.34 km", 1.4 * GM_SUN, 12.34e3),
        ("horizon 3 Msun", 3 * GM_SUN, None),
        ("horizon 10 Msun", 10 * GM_SUN, None),
        ("horizon 62 Msun (GW150914 remnant)", 62 * GM_SUN, None),
        ("horizon Sgr A* 4.3e6 Msun", 4.3e6 * GM_SUN, None),
        ("horizon M_crit = 1.9369 Msun (Schwarzschild r_s)", 1.9369 * GM_SUN, None),
    ]
    rows = []
    for name, gm, r in bodies:
        m = gm / C ** 2
        if r is None:
            r = 2 * m
        K = 48 * m * m / r ** 6
        rows.append({"where": name, "ell^4*K": L ** 4 * K, "sqrt(ell^4*K)": L * L * math.sqrt(K),
                     "ell^2/r^2 (fixed-length vacuum term, killed)": (L / r) ** 2,
                     "ell^2 r_s/r^3 (qOS s^2)": L * L * 2 * m / r ** 3})
    return rows


def eibi_map(e, P, rc):
    """E_eibi (verified): apparent fluid for kappa = -1/rho_c."""
    tau = ((1 - e / rc) * (1 + P / rc) ** 3) ** -0.5
    k = -1 / rc
    rq = (1 - tau) / k + tau * (e + 3 * P) / 2
    pq = (tau - 1) / k + tau * (e - P) / 2
    return rq, pq


def r3_nuclear(rho_c_fm):
    import nvg_heldout_joint_likelihood_audit as JL
    m = JL.build_rmf("TW99")
    sat = m.saturation()
    n0 = float(sat.get("n0", sat.get("n0_fm3", 0.153)))
    tab = m.build_table(0.1, 12.0, 250)
    n = np.asarray(tab["n_fm3"]); e = np.asarray(tab["eps"]); P = np.asarray(tab["P_cons"])
    lnP = np.log(P); lne = np.log(e)
    required = {1.5: -19.3, 2.0: -20.7, 3.0: -0.9, 4.0: 4.9}        # T4: dP_beta relative to TW99, percent (verified)
    corridor = {2.0: (0.378, 1.133), 2.8: (0.581, 1.742), 4.0: (0.364, 1.092)}   # coupling dip, percent (verified)
    rows = []
    for x in (1.0, 1.5, 2.0, 2.8, 3.0, 4.0, 5.0, 6.0):
        nn = x * n0
        ee = float(np.exp(np.interp(math.log(nn), np.log(n), lne)))
        pp = float(np.exp(np.interp(math.log(nn), np.log(n), lnP)))
        rq, pq = eibi_map(ee, pp, rho_c_fm)
        # same apparent energy density: GR pressure at eps = rq
        p_gr_at_rq = float(np.exp(np.interp(math.log(rq), lne, lnP)))
        rows.append({"x=n/n0": x, "eps_MeV_fm3": ee, "P_MeV_fm3": pp, "x_rho=eps/rho_c_percent": 100 * ee / rho_c_fm,
                     "P/rho_c_percent": 100 * pp / rho_c_fm, "Ricci_gate_9x^2_percent": 900 * (ee / rho_c_fm) ** 2,
                     "EiBI_dP_fixed_n_percent": 100 * (pq / pp - 1), "EiBI_deps_fixed_n_percent": 100 * (rq / ee - 1),
                     "EiBI_dP_fixed_eps_percent": 100 * (pq / p_gr_at_rq - 1),
                     "leading_order_-eps^2/(8 rho_c P)_percent": -100 * ee * ee / (8 * rho_c_fm * pp),
                     "required_dP_percent": required.get(x), "required_coupling_dip_percent": corridor.get(x)})
    by = {r["x=n/n0"]: r for r in rows}
    shape = (by[1.5]["EiBI_dP_fixed_eps_percent"] < 0 and by[2.0]["EiBI_dP_fixed_eps_percent"] < 0
             and by[4.0]["EiBI_dP_fixed_eps_percent"] > 0)
    size2 = abs(by[2.0]["EiBI_dP_fixed_eps_percent"] / required[2.0])
    size4 = abs(by[4.0]["EiBI_dP_fixed_eps_percent"] / required[4.0])
    size = (0.5 <= size2 <= 2.0) and (0.5 <= size4 <= 2.0)
    return {"n0_fm3": n0, "saturation": {k: float(v) for k, v in sat.items() if isinstance(v, (int, float))},
            "rows": rows, "shape_match": bool(shape), "size_match": bool(size),
            "ratio_obtained/required_at_2n0": by[2.0]["EiBI_dP_fixed_eps_percent"] / required[2.0],
            "ratio_obtained/required_at_4n0": by[4.0]["EiBI_dP_fixed_eps_percent"] / required[4.0],
            "verdict": "BRIDGE_SHAPE_OK" if (shape and size) else "NUCLEAR_GAP_REMAINS",
            "star_level_facts_from_E_eibi_verified": {
                "TW99": {"dM_max": 1.995 - 2.076, "dR_1p4_km": 12.07 - 12.34, "chi2": [11.15, 14.02]},
                "Bridge8": {"dM_max": 2.017 - 2.097, "dR_1p4_km": 12.72 - 12.95, "chi2": [25.17, 25.62]},
                "R5_requirement": "R(1.44) about -0.3 km at M_max about 2.0, or M_max +0.1 Msun at the same radius",
                "DD_family_post_hoc": {"dR_eq_1p44_km": [11.94 - 12.48, 12.29 - 12.48], "dM_max": [2.087 - 2.076, 2.112 - 2.076]}}}


def main():
    out = {"declared": json.loads((HERE / "declared.json").read_text())["what_is_computed_here"]}
    r1 = r1_numbers()
    ell = r1["ell_km"]
    r1["a_max_KerrHayward"] = {str(M): a_max(M, ell) for M in (2.6, 3, 5.4, 8, 12.4, 21.2, 30, 62)}
    quoted = {"rho_c_MeV4": 1.4292e11, "ell_km": 2.2017, "K_max_per_km": 0.6813, "M_crit_Msun": 1.9369,
              "M_baby_Msun": 0.7455, "M_min_qOS_Msun": 2.2956, "m_tachyon_MeV": 880.21, "tau_tachyon_s": 7.48e-25,
              "tau/(ell/c)": 1.02e-19, "EiBI_kappa_km2": 1.6158, "EiBI_kappa_A_m5_kg_s2": 2.7104e-3,
              "vector_energy_n0_over_rho_c(g=10.12,n0=0.16)": 8.841e-4, "W/W0_where_vector_equals_rho_c": 0.029734}
    chk = {k: {"mine": r1[k], "quoted": v, "rel_diff": r1[k] / v - 1} for k, v in quoted.items()}
    qa = {"5.4": 0.87633, "12.4": 0.97279, "21.2": 0.99033, "2.6": 0.558, "3": 0.659, "8": 0.939, "30": 0.995, "62": 0.9988}
    for k, v in qa.items():
        chk["a_max_" + k] = {"mine": r1["a_max_KerrHayward"][k], "quoted": v, "rel_diff": r1["a_max_KerrHayward"][k] / v - 1}
    qt = {"61.75": 289.62, "47.5": 309.25, "106.75": 252.6}
    for k, v in qt.items():
        chk["T_max_g" + k] = {"mine": r1["T_max_MeV_by_gstar"][k], "quoted": v, "rel_diff": r1["T_max_MeV_by_gstar"][k] / v - 1}
    qz = {"10.12": 3.75e-4, "13.29": 1.26e-4}
    for k, v in qz.items():
        chk["zeta_eq_g" + k] = {"mine": r1["zeta_eq_by_g"][k], "quoted": v, "rel_diff": r1["zeta_eq_by_g"][k] / v - 1}
    out["R1_numbers"] = r1
    out["R1_check_against_quoted"] = chk
    out["R1_max_abs_rel_diff"] = max(abs(v["rel_diff"]) for v in chk.values())
    out["R1_all_within_1e-3"] = bool(out["R1_max_abs_rel_diff"] < 1e-3)
    out["R1_outside_1e-3"] = {k: v for k, v in chk.items() if abs(v["rel_diff"]) >= 1e-3}
    out["R2_gate_hierarchy"] = r2_gates(ell, r1["rho_c_MeV_fm3"])
    out["R3_nuclear_bridge_gap"] = r3_nuclear(r1["rho_c_MeV_fm3"])
    hw = [hayward_horizons(M, ell) for M in (1.94, 2.0, 3.0, 10.0, 1e6)]
    out["R4_hayward_inner_horizon_OWN_UNVERIFIED"] = {"rows": hw,
        "exposed": bool(all(h is not None and h["kappa_minus/kappa_plus"] > 1 for h in hw if h and h["M_Msun"] >= 3))}
    (HERE / "anchor_recompute.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("R1_max_abs_rel_diff", "R1_all_within_1e-3", "R1_outside_1e-3")}, indent=1))
    for r in out["R2_gate_hierarchy"]:
        print(f'{r["where"]:52s} l4K={r["ell^4*K"]:.3e}  l2/r2={r["ell^2/r^2 (fixed-length vacuum term, killed)"]:.3e}  s2={r["ell^2 r_s/r^3 (qOS s^2)"]:.3e}')
    n3 = out["R3_nuclear_bridge_gap"]
    print("n0", n3["n0_fm3"], n3["verdict"], n3["shape_match"], n3["size_match"], n3["ratio_obtained/required_at_2n0"], n3["ratio_obtained/required_at_4n0"])
    for r in n3["rows"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for h in hw:
        print(h)


if __name__ == "__main__":
    main()
