#!/usr/bin/env python3
"""G step 6: collect results into summary.json and apply the pre-registered rules of declared.json."""
from __future__ import annotations

import json
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
L = lambda n: json.loads((HERE / n).read_text())
g1, g2, g3, g3b, g4, g4b, g5 = (L(n) for n in ("g1_tower_reduction.json", "g2_horndeski.json", "g3_tests.json",
                                              "g3b_one_function_illustration.json", "g4_collapse.json",
                                              "g4b_higher_order_checks.json", "g5_neutron_stars.json"))
# resummed 2D Lagrangian of the GH tower: check the generating functions against the per-order coefficients (n = k + 2 >= 3)
y = sp.Symbol("y")
A = y / (1 - y) - 2 * sp.log(1 - y)
B = y / (1 - y) ** 2 + 3 * y / (1 - y) - 2 * sp.log(1 - y)
Cg = 4 * y / (1 - y) ** 2 + 2 * y / (1 - y)
Dg = y / (1 - y) ** 2 + 2 * y / (1 - y)
ok = True
for k in range(1, 9):
    n = k + 2
    ser = lambda F: sp.series(F, y, 0, 10).removeO().coeff(y, k)
    ok &= ser(A) == sp.Rational(n, n - 2) and ser(B) == sp.Rational(n * (n - 1), n - 2) and ser(Cg) == 2 * (2 * n - 3) and ser(Dg) == n
zero = lambda d: all(v == "0" for v in d.values())
checks = {
    "engine_vs_brute_force_Riemann": g1["A_engine_check"]["pass"],
    "wheeler_polynomial_D_to_4 (n = 1..5)": all(str(v["D->4 coefficient of p (E_N)"]) == str(v["expected 2 (2n-4)!"]) for v in g1["B_wheeler"].values()),
    "closed_form_L_n": all(g1["C_closed_form_L_n_matches_engine"].values()),
    "vaidya_birkhoff_n4_n5": all(zero(g4b[k]) for k in ("vaidya_n4", "vaidya_n5")),
    "flrw_perfect_fluid_n1_to_5": all(zero(v) for v in g4["a_FLRW_residuals (0 = Friedmann h-class with perfect fluid)"].values())
                                   and zero(g4b["flrw_n4"]) and zero(g4b["flrw_n5"]),
    "ltb_dust_n1_to_4": all(zero(v) for v in g4["b_LTB_residuals (0 = generalized LTB solves the order-n equations with dust)"].values()) and zero(g4b["ltb_n4"]),
    "horndeski_coefficients_closed_formula": all(g2["2_closed_formula"]["matches_computed_orders"].values()),
    "horndeski_vs_KK_static (n = 2, 3)": all(zero(v) for v in g2["2b_static_check_Horndeski_vs_KK"].values()),
    "G_T = 2h', F_T = 2(h' + 2 Hdot h''), G_S = 0, E = -6h": zero(g2["4_checks_polynomial_h"]),
    "GH_resummed_2D_generating_functions": bool(ok),
    "NS_GR_regression (TW99 2.076/12.34/11.41, Bridge8 2.097/12.95/12.37)":
        abs(g5["TW99"]["GR"]["M_max"] - 2.076) < 2e-3 and abs(g5["TW99"]["GR"]["R_1.4"] - 12.34) < 5e-3 and abs(g5["Bridge8"]["GR"]["M_max"] - 2.097) < 2e-3
        and abs(g5["Bridge8"]["GR"]["R_1.4"] - 12.95) < 5e-3,
}
H = {tw: {str(h["M_sun"]): h for h in g3["horizons"][tw]} for tw in ("GH", "GC")}
ss = g3["solar_system"]["GH"]
lr = {tw: {str(x["M_sun"]): x for x in g3["light_ring"][tw]} for tw in ("GH", "GC")}
key = {
    "ell_km": g3["constants"]["ell_km"],
    "M_crit_GH_Msun": g3["M_crit_GH_Msun (3 sqrt3/4 ell)"], "M_min_GC_Msun": g3["M_min_GC_Msun (8/(3 sqrt3) ell)"],
    "GH_sup_ell4_K": 24.0, "GH_sup_K_km^-4": g3["Kretschmann"]["GH_sup_K_per_km4"],
    "kappa_minus/kappa_plus": {tw: {m: H[tw][m]["ratio"] for m in ("3.0", "10.0", "62.0", "1000000.0")} for tw in ("GH", "GC")},
    "solar": {"Earth dg/g": ss["Earth_surface_gravity"]["rel_shift"], "GP-B geodetic rel": ss["GP-B_geodetic"]["rel_shift"],
              "LAGEOS-II perigee rel": ss["LAGEOS-II"]["rel_shift_exact"], "Mercury rel": ss["Mercury"]["rel_shift_exact"],
              "Cassini gamma_eff-1": ss["Cassini"]["gamma_eff_minus_1"]},
    "light_ring_10Msun": {tw: {k: lr[tw]["10.0"][k] for k in ("dOmega/Omega (Re omega)", "dlambda/lambda (Im omega)", "d b_c/b_c (shadow)")} for tw in ("GH", "GC")},
    "light_ring_62Msun_dOmega": {tw: lr[tw]["62.0"]["dOmega/Omega (Re omega)"] for tw in ("GH", "GC")},
    "FLRW": {"GH": "ell^2 H^2 = x/(1+x), no bounce, H -> c/ell", "GC": "ell^2 H^2 = x(1-x), bounce at rho_c, branch point of h at rho_c/2",
             "BBN dH/H": g3["FLRW"]["BBN"]["GH dH/H"], "c_T-1 today (Horndeski lift)": g3["FLRW"]["c_T_today (Horndeski lift)"]["GH c_T - 1"]},
    "tensor (Horndeski lift)": {"G_T": "2 h'(H^2)", "c_T^2 GH radiation": "(1-7x)/(1+x) < 0 for rho > rho_c/7 (T > 178-190 MeV)",
                                "c_T^2 GC radiation": "1 - 8x/(1-2x) < 0 for rho > rho_c/10; G_T < 0 for rho_c/2 < rho < rho_c", "G_S": "0 identically"},
    "neutron_stars": {nm: {g: {"M_max": g5[nm][g]["M_max"], "R_1.4": g5[nm][g]["R_1.4"], "R_2.0": g5[nm][g]["R_2.0"]} for g in ("GR", "GH", "GC")}
                      for nm in ("TW99", "Bridge8")},
    "neutron_star_shifts": {nm: {g: g5[nm][g + "_minus_GR"] for g in ("GH", "GC")} for nm in ("TW99", "Bridge8")},
    "NS_partial_5_term_static": {nm: {g: {"chi2": g5[nm]["partial_5_term_static"][g]["chi2_5_terms_static"],
                                          "max|z| radii": g5[nm]["partial_5_term_static"][g]["max_abs_z_radius_terms"]} for g in ("GR", "GH", "GC")}
                                 for nm in ("TW99", "Bridge8")},
    "one_function_illustration": {"M_min_Msun": g3b["minimal_black_hole_mass_Msun"], "sup ell^4 K": g3b["static_core"]["sup ell^4 K"],
                                  "ghost window x": g3b["FLRW"]["tensor ghost window in the Horndeski lift"]},
}
criteria = [
    {"id": "C1 (GH tower)", "result": "FAIL", "detail": "ell^2 H^2 = x/(1+x): no H = 0 at finite density, de Sitter past with H = c/ell (e-fold 7.34 us). No bounce; T_max is not defined."},
    {"id": "C1 (GC tower)", "result": "OPEN", "detail": "bounce exactly at rho_c (ell^2 H^2 = x(1-x), residual 0), but H^2 reaches the branch point of h at rho_c/2: the power-series action ends there; the bounce lives on the second sheet (h' < 0, no GR limit). By the declared rule this is not a clean pass."},
    {"id": "C2 (GH tower)", "result": "PASS", "detail": "vacuum solution = Hayward for every M, ell^4 K <= 24 (K <= 1.02 km^-4) independent of M; Birkhoff and generalized Vaidya checked here for n = 1..5, FLRW n = 1..5, LTB dust n = 1..4 from the 2D action. E = 0 dust: no bounce, R ~ exp(-tau/ell), matter density unbounded while curvature is bounded; bound dust bounces at R ~ 0.3-0.65 ell inside r_minus (rho = 14-2600 rho_c) and leaves through the inner horizon. kappa_-/kappa_+ = 4.4, 23, 2.7e6 (3, 10, 1e6 Msun) but K stays <= 24/ell^4 for any mass function. Caveats: spherical sector only; pressure and the global fate behind r_minus not computed."},
    {"id": "C2 (GC tower)", "result": "FAIL", "detail": "vacuum qOS solution is singular at r = 0 (ell^4 K ~ 468 u^4); E = 0 dust bounces at rho_c before reaching it, shell crossing after the bounce for realistic profiles, curvature unbounded under mass growth (kappa_-/kappa_+ = 5.1, 63, 4.4e8)."},
    {"id": "C3", "result": "PASS", "detail": "both towers, corrections scale with u = 2 M ell^2/r^3: Earth dg/g = -6.7e-16, GP-B geodetic -2.5e-16, LAGEOS-II perigee -1.3e-7 of GR, Mercury -6.4e-15 of GR, Cassini gamma_eff - 1 = -2.4e-18; light ring 10 Msun: +1.66e-3 (Re), -3.3e-3 (Im), shadow -1.7e-3; 62 Msun 4.3e-5; Sgr A* 9e-15. Not computed: frame dragging, binaries, true gravitational QNMs (non-spherical sector of the 4D lift unknown)."},
    {"id": "C4 (Horndeski lift, cosmology)", "result": "FAIL", "detail": "G_T = 2 h'(H^2), F_T = 2(h' + 2 Hdot h''), G_S = 0 identically (scalar strongly coupled at all times). GH: c_T^2 = (1-7x)/(1+x) < 0 for rho > rho_c/7 in radiation; GC: c_T^2 < 0 for rho > rho_c/10 and G_T < 0 (ghost) for rho_c/2 < rho < rho_c. Any bounce in the class needs a sign change of h'. Agrees with Tsujikawa 2505.20586 (abstract only)."},
    {"id": "C4 (non-polynomial lift, black holes)", "result": "OPEN", "detail": "the 4D pure-metric lift is non-polynomial in curvature and is controlled only on spherical and FLRW backgrounds (literature, snippets only); linear perturbations around Minkowski/Schwarzschild were not available to me."},
    {"id": "C5", "result": "PASS", "detail": "c_T - 1 = -3 x_0 = -2.4e-46 today in the Horndeski lift."},
    {"id": "C6", "result": "PASS", "detail": "dH/H = -1.24e-11 at T = 1 MeV (both towers)."},
    {"id": "C7", "result": "OPEN", "detail": "no continuous number beyond ell; but the tower is an infinite sequence of pure numbers chosen by hand (geometric for Hayward, Catalan for the bounce), and the Hayward numbers and the bounce need different towers. A one-function tower with bounce + regular (AdS-like) core exists (illustration G = u(1-u)/(1+u^2), M_min = 2.47 Msun) but is not unique and does not give the Hayward numbers."},
    {"id": "C8", "result": "OPEN", "detail": "modified TOV (derived here, GR regression exact): TW99 M_max 2.076 -> 2.400 (GH), 2.433 (GC); R(1.4) 12.34 -> 12.68, 12.69 km; R(2.0) 11.41 -> 12.26, 12.28 km. Bridge8: M_max 2.097 -> 2.373, 2.394; R(1.4) 12.95 -> 13.22, 13.23. Shift rule (M_max >= 2.07) holds; joint 8-term test not feasible (no tidal equations). Partial 5-term static statistic: TW99 9.99 -> 7.58 with J0614 |z| 2.01 -> 2.35; Bridge8 11.06 -> 12.58."},
    {"id": "C9", "result": "OPEN", "detail": "bypassed: rho_c enters as a constant of geometry, there is no W = 0 core. The NVG matter itself is compressed far above rho_c inside the hole (14-2600 rho_c at the bounce of a bound ball, unbounded for E = 0)."},
    {"id": "GX (4D, no extra dimensions)", "result": "OPEN", "detail": "polynomial pure gravity needs D >= 5 (single zero (D-4) of the Wheeler coefficient at every order, checked n <= 5). In 4D: non-polynomial metric theories (spherical sector = the 2D action used here) or the Horndeski tower with an extra scalar, which has FLRW and planar but no common spherical branch (scalar current factor (2n-3) f (w-1)^2 - 1, n = 2, 3, 4)."},
]
summary = {
    "candidate": "G: curvature-gated pure-gravity tower (h-class), couplings alpha_n = c_n ell^(2(n-1)); towers GH (Hayward) and GC (Catalan/qOS)",
    "overall_verdict": "ANCHORS_SPLIT_PERSISTS / G does not pass as one action: bridge exists as a class (one function G(u) for FLRW and black holes, covariant in the spherical sector), "
                       "core passes in GH, bounce only in GC with a branch point and a tensor ghost window; perturbative health fails or is unknown",
    "checks": checks, "all_checks_pass": all(checks.values()), "key_numbers": key, "criteria": criteria,
    "literature_not_verified (arXiv blocked; search snippets or memory only)": [
        "Bueno-Cano-Hennigar 2403.04827; Bueno-Cano-Hennigar-Hu 2412.02740, 2412.02742, 2505.09680",
        "Bueno-Cano-Hennigar-Murcia 2509.19016 (4D non-polynomial quasi-topological gravities); Bueno-Hennigar-Murcia 2510.25823",
        "Borissova-Carballo-Rubio 2602.16773; Borissova-Magueijo 2603.17654; Konoplya 2603.03189",
        "Fernandes 2504.07692; Tsujikawa 2505.20586", "Frolov-Zelnikov 2601.01861; Di Filippo-Kolar-Kubiznak 2404.07058; Di Filippo-Kubiznak-Srinivasan (number not seen)",
        "Colleaux-Chinaglia-Zerbini 2017; Casalino-Colleaux-Rinaldi-Vicentini 2020 (memory only)",
    ],
}
(HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps({"checks": checks, "all": summary["all_checks_pass"]}, indent=1))
print(json.dumps(key, indent=1, default=float)[:3500])
