#!/usr/bin/env python3
"""Assemble computed_results.json and result.json for structural/ from the partial_*.json files."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = {p.stem.replace("partial_", ""): json.loads(p.read_text()) for p in sorted(HERE.glob("partial_*.json"))}
(HERE / "computed_results.json").write_text(json.dumps(P, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

sc, A, Bg, C, D, ST, EV, EXI, EM, ES, ER = (P[k] for k in
    ("scales", "a_potentials", "b_gauge", "c_cuscuton", "d_altsource", "static", "e_validate", "e_xi", "e_mass", "e_sextic", "e_refine"))
decl = json.loads((HERE / "declared_before_compute.json").read_text())

s0 = sc["scales_rho_c"]
nvg_v = Bg["NVG_vortices"]
ms_m = EXI["MS_plus_xi"]["MS_matched_517MeV"]["rows"]
ms_s = EXI["MS_plus_xi"]["MS_SVZ_250MeV"]["rows"]
f = lambda x, n=4: float(f"{x:.{n}g}")


def sc_row(label, rho_over, src, metric, note=""):
    rho = rho_over * sc["rho_c_MeV4"]
    if rho <= 0:
        return {"case": label, "rho_core_over_rho_c": rho_over, "ell_km": None, "M_crit_Hayward_Msun": None,
                "M_sharp_core_Msun": None, "metric": metric, "source": src, "note": note}
    H = math.sqrt(rho / 3.0 * 8 * math.pi * 6.70883e-45)
    ell = 197.3269804 / H * 1e-18
    return {"case": label, "rho_core_over_rho_c": f(rho_over, 5), "ell_km": f(ell, 5),
            "M_crit_Hayward_Msun": f(3 * math.sqrt(3) / 4 * ell / 1.476625038, 5),
            "M_sharp_core_Msun": f(0.5 * ell / 1.476625038, 5), "metric": metric, "source": src, "note": note}


consequences = [
    sc_row("author: quartic, rho_c = U_W(0)", 1.0, "Frontier 15", "would be dS + Hayward; but W = 0 is a hilltop (decay ~1e-24 s)"),
    sc_row("Paper-2 Migdal-Shifman, curvature-matched (E_vac^1/4 = 517.03 MeV)", 0.5, "a", "degenerate hilltop; roll-off ~1.5 e-folds (16 us)"),
    sc_row("Paper-2 Migdal-Shifman, SVZ (E_vac^1/4 = 250 MeV)", A["numeric"]["MS_variants"][0]["U0_over_rho_c"], "a", "degenerate hilltop"),
    sc_row("Frontier-8 CW bag lambda W0^4/16", 0.25, "a", "degenerate hilltop at T = 0 (cusp with chiral tilt)"),
    sc_row("cuscuton total, maximum F = rho_c/4 (transient)", 0.25, "d", "instantaneous dS only (|w+1| < 0.1 for ~0.28 us)"),
    sc_row("cuscuton total with vacuum core rho_v = U(0) = rho_c", 0.0, "d", "F = 0: flat interior, no dS core"),
    sc_row("ONE-PARAMETER sextic, m_W fixed, A = A* (metastable for t_U)", ER["a_star"]["U0_over_rho_c"], "e",
           "interior exactly dS, but fm-thin scalar wall: sharp-core/BGG profile, not smooth Hayward",
           "U(0) <= this value is required; 1e20-core variant gives %.4f" % ER["a_star_with_1e20_cores"]["U0_over_rho_c"]),
    sc_row("ONE-PARAMETER sextic, U(0) = rho_c fixed (m_W -> %.0f MeV)" % ER["b_star"]["m_W_MeV"], 1.0, "e",
           "interior dS, sharp-core/BGG profile", "breaks the frozen W curvature (m_W x %.2f)" % ER["b_star"]["m_W_over_NVG"]),
]

result = {
    "question": "Direction 3 (structural/): can a term ALREADY in the NVG theory family make W = 0 a local minimum (metastable for the age of the Universe), or give the core vacuum energy from another source? If not, what is the minimal one-parameter term?",
    "declared_before_compute": decl,
    "derivation": {
        "a_potentials": [
            "Quartic U = (lambda/4)(W^2 - W0^2)^2: U(0) = rho_c = 1.429e11 MeV^4, U'(0) = 0, U''(0) = -lambda W0^2 = -7.748e5 MeV^2 (tachyon 880.2 MeV), U'''(0) = 0, U''''(0) = 6 lambda = 6.3. Non-degenerate maximum. Exact identity |U''(0)| = 4 U(0)/W0^2 (used in e).",
            "Migdal-Shifman U = E_vac[x^4(4 ln x - 1) + 1] and the trace-anomaly dilaton B0 W0^4[x^4(ln x - 1/4) + 1/4] are the same function (sympy: identical for B0 = 4 E_vac/W0^4). U(0) = E_vac; U'(0+) = U''(0+) = U'''(0+) = 0; U''''(W) = 16 E_vac (6 ln x + 11)/W0^4 -> -infinity. U - U(0) = E_vac x^4 (4 ln x - 1) < 0 for 0 < x < e^(1/4): W = 0 is a STRICT but DEGENERATE maximum (flat to fourth order, with a log); U''(W) < 0 for 0 < x < e^(-1/3). Curvature-matched E_vac = lambda W0^4/8 = rho_c/2 exactly (E_vac^1/4 = 517.03 MeV).",
            "Frontier-8 / recondensation CW form (lambda/4) W^4 (ln x - 1/4): same degenerate maximum, U(0) = 0, bag U(0) - U(W0) = lambda W0^4/16 = rho_c/4, U''(W0) = lambda W0^2 (half the NVG curvature). With the chiral tilt -b|W| (b = (2/3) 272^3 = 1.341e7 MeV^3, on at T << T_chi = 132 MeV) W = 0 is a cusp maximum, not stationary (U'(0+) = -b). At T > 0 with the tilt off, U''(0) = 2 d_cw T^2 > 0 (d_cw = 0.496): a local minimum, the only one already in the family (see e for its bounce).",
            "Recondensation branch A at T = 0 reduces to the quartic (lambda = 1.02 there). Medium terms: fixed baryon density adds g_omega^2 n_B^2/(2 q_phi^2 W^2) -> +infinity (contract no-go, W = 0 needs n_B = 0); a timelike A0 lowers m^2(0) by (q_phi A0)^2; only a magnetic field raises it (b).",
        ],
        "b_gauge": [
            "Abelian-Higgs normalisation of verification/contracts/source_complete_action.md; beta = m_W^2/m_A^2 = 2 lambda/q_phi^2 = %.6f (type II). Nielsen-Olesen BVP in x = m_A r: f'' + f'/x - n^2(1-a)^2 f/x^2 - (beta/2) f(f^2 - 1) = 0, a'' - a'/x + f^2(1 - a) = 0; T_n = pi W0^2 eps_n." % Bg["NVG_beta"],
            "Unit vortex: eps_1 = %.5f, T_1 = %.4e MeV^2 = %.4e MeV/fm = %.3e J/m, G mu = %.2e; W = 0 only on the axis, f = 1/2 at r = %.3f fm. Giant vortices: eps_2/2 = %.5f, eps_3/3 = %.5f > eps_1, so an n-fold W = 0 tube splits (type II). On the axis q B(0) = %.2f lambda W0^2: the core zero is topological, not a locally stable W = 0 phase." % (
                nvg_v[0]["eps_T_over_piW0^2"], Bg["T1_MeV2"], Bg["T1_MeV_per_fm"], Bg["T1_J_per_m"], Bg["G_mu"], nvg_v[0]["core_radius_fm"],
                nvg_v[1]["eps_per_n"], nvg_v[2]["eps_per_n"], nvg_v[0]["qB0_over_lambdaW0^2"]),
            "Lowest Landau level: around W = 0 in a uniform field omega^2 = k_z^2 + (2l+1) q_phi B + U''(0), so W = 0 is locally stable iff q_phi B >= lambda W0^2, i.e. B >= B_c2 = %.4e MeV^2 = sqrt(beta) H_c (textbook H_c2 = sqrt2 kappa H_c reproduced). The magnetic energy then is B^2/2 >= beta rho_c = %.3f rho_c, larger than the vacuum energy it protects; core stress rho = %.3f rho_c, p_par = -rho, p_perp = +%.3f rho_c (mean w = %.3f; tangled field w = %.3f)." % (
                Bg["LLL"]["B_c2_MeV2"], Bg["LLL"]["magnetic_energy_needed_over_rho_c"], Bg["LLL"]["core_stress_uniform_B_c2"]["rho_over_rho_c"],
                Bg["LLL"]["core_stress_uniform_B_c2"]["p_perp_over_rho_c"], Bg["LLL"]["core_stress_uniform_B_c2"]["w_mean"], Bg["LLL"]["core_stress_tangled_B_c2"]["w"]),
            "Macroscopic tube of radius ell at B_c2: %.2e flux quanta, unstable to fragmentation (type II). Monopole: vacuum manifold S^1 has pi_2 = 0, no regular monopole; a Dirac charge n = %.2e would hold W = 0 out to r = ell, but its Reissner-Nordstrom term there is 3 beta = %.2f times the de Sitter term (magnetic RN interior, eps ~ r^-4). A radial field does have the Hayward sign structure (eps + P_r = 0, eps + P_t = B^2) but not a de Sitter plateau. Coulomb-phase bag (massless vector as radiation inside W = 0): pressure balance gives rho_in = 4 U(0), p_in = 0 (MIT bag), not p = -rho." % (
                Bg["macroscopic_tube_radius_ell"]["flux_quanta_needed"], Bg["monopole"]["dirac_charge_needed_for_W0_region_radius_ell"], Bg["monopole"]["RN_charge_term_numeric"]),
        ],
        "c_cuscuton": [
            "The cuscuton of COVARIANT_BOUNCE_COMPLETION_RU.md has no W in its action (L = -sqrt(2X) - V(Psi)); it reaches W only through the metric. Every term of delta T_mu nu linear in delta W carries dW/dt or U'(W), both zero at W = 0 (sympy: the linear delta T matrix is identically 0). Hence delta W decouples from metric and cuscuton perturbations at linear order and m^2_eff(W = 0) = U''(0) exactly, in any gauge: -lambda W0^2 = -(880.2 MeV)^2 for the quartic, 0 (still a maximum) for MS.",
            "Friction: cuscuton H^2 = rho(1 - rho/rho_c)/(3 M^2) (sympy re-derived with Psidot = 2x(rho+P), V_Psi = 3H, P_tot = (rho+P)F' - F, L_X + 2X L_XX = 0). H_max = %.3e MeV, 3 H_max/m_tach = %.2e; at rho = U(0) = rho_c the cuscuton gives H = 0 exactly. Roll-off time changes by < %.0e relative. The cuscuton constraint V_Psi = 3H fixes Psi, never W; 'infinite sound speed' is a property of its own (non-propagating) sector." % (C["H_max_cuscuton_MeV"], C["3H_max_over_m_tach"], C["roll_time_relative_change_bound"]),
            "For a pure vacuum core (rho + P = 0) Psidot = 0, i.e. X = 0, where L = -sqrt(2X) is not differentiable: the completion sits at its singular point.",
        ],
        "d_alternative_source": [
            "Cuscuton alone: rho_Psi = V = -rho^2/rho_c <= 0, P_Psi = -(1 + 2w) rho^2/rho_c for matter P = w rho, w_Psi = 1 + 2w. It is a negative-energy component; p = -rho only if the matter already has w = -1. It cannot be the positive-energy source of a core.",
            "Total: rho_tot = F(rho) = rho(1 - rho/rho_c) <= rho_c/4 (verified, maximum at rho = rho_c/2). At the maximum P_tot = -F for ANY matter EOS (F' = 0), but only instantaneously: |w_eff + 1| < 0.1 lasts dt = 0.1/(3 H_max (1+w)^2) = %.3g us for w = 1/3. Maximum effective density rho_c/4 -> ell' = 2 ell = %.4f km, M_crit(Hayward) = %.4f M_sun, sharp-core threshold %.4f M_sun. A vacuum core at rho_v = U(0) = rho_c (the Frontier-15 identification) has F = 0: the cuscuton cancels it completely (flat interior). In general F(rho) <= rho: the cuscuton can only lower the core density." % (
                D["total_effective"]["duration_near_F_max"]["w=0.3333"]["dt_s"] * 1e6, D["total_effective"]["scales_at_F_max"]["ell_km"],
                D["total_effective"]["scales_at_F_max"]["M_crit_Hayward_Msun"], D["total_effective"]["scales_at_F_max"]["M_sharp_core_threshold_Msun"]),
            "Dense-matter trace anomaly with W at W0: U(W0) = 0, no bag term. Paper-2 Bridge-8 winner P/eps in [%.4f, %.3f]; thermal axis (mu_B = 0) P/eps in [%.3f, %.3f]. p = -rho would need Delta = 1/3 - P/eps = 4/3." % (
                D["dense_matter_trace_anomaly"]["Bridge8_winner_P_over_eps_min"], D["dense_matter_trace_anomaly"]["Bridge8_winner_P_over_eps_max"],
                D["dense_matter_trace_anomaly"]["thermal_axis_P_over_eps_min"], D["dense_matter_trace_anomaly"]["thermal_axis_P_over_eps_max"]),
        ],
        "e_minimal_term": [
            "Curvature coupling +(1/2) xi R W^2, R = 12 H^2: quartic needs 12 xi H^2 > lambda W0^2 with 3 M^2 H^2 = lambda W0^4/4, i.e. xi > M^2/W0^2 = %.4e (lambda cancels because |U''(0)| = 4 U(0)/W0^2). If M is the core Planck mass, the W0 vacuum then has M_eff^2 = M^2 - xi W0^2 <= 0 (antigravity / ghost). If M_P is the observed Planck mass in the W0 vacuum, M_core^2 = M_P^2 + xi W0^2 and m^2(0) = -lambda W0^2 M_P^2/(M_P^2 + xi W0^2) < 0 for EVERY xi > 0: exact no-go. Conformal xi = 1/6 gives 12 xi H^2/(lambda W0^2) = %.2e (short by %.1e). xi < 0 destabilises further." % (
                EXI["quartic"]["xi_needed_if_core_Planck_mass_is_M_P"], EXI["quartic"]["conformal_xi_1/6_ratio_12xiH2_over_lambdaW02"], EXI["quartic"]["conformal_shortfall_factor"]),
            "Migdal-Shifman / trace-anomaly dilaton + xi R W^2: since U''(0) = 0, ANY xi > 0 makes W = 0 a local minimum (conformal xi = 1/6 included). But the inverted log-quartic coupling at W ~ H is lambda_eff = 4(E_vac/W0^4)(4 ln(W0/W) + 1) ~ 95 (matched), so the decay exponent stays O(1): xi = 1/6 -> Hawking-Moss B = %.3f (matched) / %.2f (SVZ); xi in [0.5, 1e4] -> CDL in fixed dS B = %.3f-%.3f / %.2f-%.2f (agrees with flat O(4) to <0.5%% for xi >= 10); xi = 1.16e17 (largest xi that keeps the W kinetic mixing 6 xi^2 W0^2/M_P^2 < 1%%, i.e. the nuclear sector intact) -> B = %.3f / %.2f. Required B for one core to survive t_U: %.0f-%.0f. Core lifetime ~ (ell/c) e^B: %.1e s (matched, xi = 1/6), %.1e s (SVZ, xi = 1/6)." % (
                ms_m[0]["B_HM"], ms_s[0]["B_HM"], ms_m[1]["B_min"], ms_m[6]["B_min"], ms_s[1]["B_min"], ms_s[6]["B_min"], ms_m[-1]["B_min"], ms_s[-1]["B_min"],
                min(ms_m[0]["B_req_HM_ln(tU H)"], ms_s[0]["B_req_HM_ln(tU H)"]), max(ms_m[-1]["B_req_CDL"], ms_s[-1]["B_req_CDL"]),
                ms_m[0]["lifetime_s_estimate"], ms_s[0]["lifetime_s_estimate"]),
            "Mechanism-independent: MS + any core-only mass m: B(m) reaches B_req only at m* = %.1f MeV (matched) / %.2f MeV (SVZ); W = 0 becomes the global minimum at m = %.1f / %.1f MeV. Via xi R this needs xi* = %.2e / %.2e (xi W0^2/M_P^2 = %.2f / %.3f), where the W kinetic term is enhanced by K - 1 = 6 xi^2 W0^2/M_P^2 = %.1e / %.1e: the physical W mass drops from 1245 MeV to %.1e / %.1e MeV and W becomes a gravitational-strength km-range scalar. Excluded by the nuclear sector. For the quartic any core-only mass must exceed 880.2 MeV." % (
                ER["MS_matched_517MeV"]["m_star_MeV"], ER["MS_SVZ_250MeV"]["m_star_MeV"], EM["MS_matched_517MeV"]["m_abs_stable_MeV"], EM["MS_SVZ_250MeV"]["m_abs_stable_MeV"],
                ER["MS_matched_517MeV"]["xi_star_test_field"], ER["MS_SVZ_250MeV"]["xi_star_test_field"], ER["MS_matched_517MeV"]["xi_star_W0^2_over_M_P^2"], ER["MS_SVZ_250MeV"]["xi_star_W0^2_over_M_P^2"],
                ER["MS_matched_517MeV"]["K_minus_1_at_xi_star"], ER["MS_SVZ_250MeV"]["K_minus_1_at_xi_star"],
                ER["MS_matched_517MeV"]["physical_m_W_at_xi_star_MeV"], ER["MS_SVZ_250MeV"]["physical_m_W_at_xi_star_MeV"]),
            "Thermal mass (Frontier-8 CW, T > T_chi so the tilt is off): local minimum, but S3/T = %.1f at T = %.0f MeV and %.1f at T = %.0f MeV (this solver on Frontier-8's own potential) against ln(T^4 ell^3 t_U) ~ 220; the hot core is also radiation-loaded (w ~ -0.45 at T = 200 MeV) and needs a heat source." % (
                EV["frontier8_O3_crosscheck"][0]["S3_over_T_mine_Derrick"], EV["frontier8_O3_crosscheck"][0]["T_MeV"], EV["frontier8_O3_crosscheck"][1]["S3_over_T_mine_Derrick"], EV["frontier8_O3_crosscheck"][1]["T_MeV"]),
            "Potential deformations: a pure W^6 add-on leaves U''(0) = -lambda W0^2 (cannot work). Sextic family U = (W^2 - W0^2)^2 (A + B W^2) with m_W fixed (A + B W0^2 = lambda/4): U''(0) = 2 W0^2 (lambda/4 - 3A), so W = 0 is a local minimum iff A < lambda/12, i.e. U(0) < rho_c/3 (U(0) = rho_c and m_W cannot both be kept). Flat O(4) bounce (W0 scales out): B(A) = 34.1 (A = 0.087) ... 236.6 (A = 0.065) ... 7383 (A = 0.025). Metastable for t_U in one core iff A <= A* = %.5f -> U(0) <= %.4f rho_c (with ~1e20 cores: %.4f rho_c); mass at W = 0 is %.0f MeV. Keeping U(0) = rho_c instead (A = lambda/4, B free) needs B >= %.4f, i.e. m_W = %.0f MeV (x%.2f the frozen value). An octic keeping U(0), W0, m_W and U''(0) > 0 is unbounded below." % (
                ER["a_star"]["a"], ER["a_star"]["U0_over_rho_c"], ER["a_star_with_1e20_cores"]["U0_over_rho_c"], ER["a_star"]["m0_at_W0eq0_MeV"],
                ER["b_star"]["b"], ER["b_star"]["m_W_MeV"], ER["b_star"]["m_W_over_NVG"]),
        ],
        "D_metric": [
            "Static W(r): eps + P_t = 0 and eps + P_r = f W'^2 (sympy). Hayward needs eps + P_r = 0 with eps + P_t = 3q eps/(1+q) > 0. So no static scalar profile reproduces Hayward; a metastable W = 0 interior gives exact p = -rho inside, joined by an fm-thin wall to Schwarzschild: the sharp-core / BGG profile, static only at M~ = 1/2 and there unstable (maximum of the BGG potential, causal/ derivation).",
        ],
    },
    "validation": [
        {"check": "Author scales from rho_c = lambda W0^4/4", "result": {"ell_km": f(s0["ell_km"], 6), "M_crit": f(s0["M_crit_Hayward_Msun"], 6), "M_baby": f(s0["M_sharp_core_threshold_Msun"], 6)},
         "status": "pass (2.2017 km, 1.9369, 0.7455 M_sun)"},
        {"check": "Nielsen-Olesen BPS point beta = 1: T_n = pi W0^2 n", "result": [{k: r[k] for k in ("n", "eps", "rel_err", "virial_E_B_over_E_U")} for r in Bg["validation_BPS_beta1"]],
         "status": "pass (rel err <= 2.3e-7; Derrick virial E_B = E_U to 1e-11 at beta = 1, 1e-7 at beta = 2.53)"},
        {"check": "GL textbook H_c2/H_c = sqrt(2) kappa = sqrt(beta) from the LLL criterion", "result": {"ratio": Bg["LLL"]["B_c2_over_H_c"], "sqrt_beta": Bg["LLL"]["sqrt_beta"]}, "status": "pass (exact)"},
        {"check": "Flat O(4) bounce vs Coleman thin wall 27 pi^2 sigma^4/(2 eps^3)", "result": [{"eps": r["eps"], "B_num": f(r["B_numeric"], 7), "B_thin": f(r["B_thin_wall"], 7), "ratio": f(r["ratio"], 5), "(1-ratio)/eps^2": f((1 - r["ratio"]) / r["eps"] ** 2, 4)} for r in EV["coleman_thin_wall_O4"]],
         "status": "pass: ratio -> 1 with (1 - ratio)/eps^2 converging to 6.42; Derrick (B = T/2) and direct action agree to <= 1e-6"},
        {"check": "O(3) solver on Frontier-8's own potential (same bounce centre)", "result": EV["frontier8_O3_crosscheck"],
         "status": "bounce centre reproduced (611.55 vs 611.545 MeV; 560.93 vs 560.83 MeV). Action differs: Frontier 8 integrates max(0, V - V_fv), which drops the negative interior energy; my Derrick and direct actions agree to 1e-12. Side finding, not used here."},
        {"check": "Fixed-dS CDL solver -> flat O(4) as H/m -> 0", "result": [{"xi": r["xi"], "B_dS": r.get("B_CDL_fixed_dS"), "B_flat": r.get("B_flat")} for r in ms_m[1:7]],
         "status": "pass (0.30 vs 0.30 at xi = 0.5; identical to 1e-7 at xi = 1e4)"},
        {"check": "Herranen-Markkanen-Nurmi-Rajantie form (m^2 = 12 xi H^2, Hawking-Moss), SM-like lambda", "result": EV["herranen_form_validation"]["rows"],
         "status": "pass: xi_min = 0.044-0.062 for lambda = -0.01..-0.02 and N = 60, vs literature xi_EW >~ 0.06 (PRL 113, 211102) and tree-level xi >~ 0.1; xi < 1/6 so Hawking-Moss is the right instanton there"},
        {"check": "Cuscuton identities (sympy)", "result": C["sympy_checks_all_zero"], "status": "pass (all residuals 0)"},
        {"check": "Linear decoupling of delta W at W = 0 (sympy)", "result": C["linear_deltaT_at_W0eq0"], "status": "pass (identically zero)"},
        {"check": "Static scalar stress tensor (sympy)", "result": ST["static_scalar_sympy"], "status": "pass"},
        {"check": "Trace-anomaly dilaton form = Migdal-Shifman form", "result": A["trace_anomaly_form_equals_MS_with_B0_eq_4Evac_over_W0^4"], "status": "pass"},
    ],
    "key_results": [
        "[a] No potential form in the family has a minimum at W = 0. Quartic: U''(0) = -lambda W0^2 (880.2 MeV tachyon). Migdal-Shifman = trace-anomaly dilaton: U' = U'' = U''' = 0, U'''' -> -inf, U - U(0) = E_vac x^4(4 ln x - 1) < 0: strict degenerate maximum. Frontier-8 CW: same, plus a cusp from the chiral tilt at T = 0.",
        "[b] The gauge sector stabilises W = 0 locally only in a magnetic field q_phi B >= lambda W0^2 (B_c2 = sqrt(beta) H_c), whose energy beta rho_c = 2.53 rho_c exceeds the vacuum energy; the stress is then anisotropic (p_perp = +1.53 rho_c), not de Sitter. beta = 2.53 vortices: T_1 = 1.216 pi W0^2 = 2.82e6 MeV^2 (1.43e4 MeV/fm), core 0.16 fm, eps_n/n rising (type II), so no macroscopic W = 0 tube; no regular monopole (pi_2 = 0); a Dirac-monopole core is magnetic RN, not dS.",
        "[c] Cuscuton: m^2_eff(W = 0) = U''(0) exactly (delta W decouples at linear order; the cuscuton does not contain W). 3H/m_tach <= 1.5e-19; at rho = rho_c the cuscuton sets H = 0. No freezing.",
        "[d] Cuscuton energy rho_Psi = -rho^2/rho_c <= 0; total F = rho(1 - rho/rho_c) <= rho_c/4 (verified) with p = -F only instantaneously (~0.28 us); max gives ell' = 2 ell = 4.4033 km, M_crit = 3.874 M_sun. With rho_v = U(0) = rho_c, F = 0 (no dS core). Dense matter at W0: P/eps in [0.004, 0.385].",
        "[e] xi R W^2: quartic impossible for every xi (exact: m^2(0) = -lambda W0^2 M_P^2/(M_P^2 + xi W0^2)); conformal xi = 1/6 short by 4.8e37. MS dilaton: any xi > 0 gives a local minimum, but B <= 0.58 (matched) / 10.6 (SVZ) for all xi that keep the nuclear sector, vs B_req ~ 50-140; xi = 1/6 gives B_HM = 0.27 / 4.96, core lifetime ~14 us / ~6 ms.",
        "[e] Minimal one-parameter term: sextic U = (W^2 - W0^2)^2 (A + B W^2) at fixed m_W. Metastable for t_U iff A <= 0.0654, i.e. U(0) <= 0.249 rho_c: ell >= 4.41 km, M_crit(Hayward) >= 3.88 M_sun, sharp-core threshold >= 1.49 M_sun. Not a discrete or natural value; it moves every rho_c-derived number by ~x2.",
    ],
    "criteria": {
        "M": "FAIL with zero new parameters: no family term gives U_eff''(0) > 0 with B > B_req. Local minima exist only for (i) MS + xi R (any xi > 0; xi R is not in the action, but the conformal xi = 1/6 is a discrete, parameter-free choice) with B <= 0.58 / 10.6, (ii) thermal CW with S3/T ~ 20-25, (iii) magnetic B >= B_c2 (not a vacuum). With one new parameter (sextic A <= 0.0654) M passes.",
        "D": "FAIL: no zero-parameter route gives a long-lived p = -rho core. Magnetic cores: anisotropic (w_mean ~ -0.04) or magnetic RN; Coulomb bag: p = 0, rho = 4U(0); cuscuton: p = -F only instantaneously, F <= rho_c/4, F = 0 at rho_c. Even the one-parameter metastable W = 0 gives an exact dS interior with an fm-thin wall (sharp-core/BGG metric), not smooth Hayward.",
        "H": "No zero-parameter route keeps the author's numbers. The only metastable variant (sextic) forces U(0) <= 0.249 rho_c: ell >= 4.41 km = 2.00 x 2.2017 km, M_crit(Hayward) >= 3.88 M_sun (author 1.9369), sharp-core/baby threshold >= 1.49 (author 0.7455). The thin-wall profile makes the relevant horizon threshold the sharp-core one (0.5 ell c^2/G), not Hayward's 1.299 ell c^2/G.",
    },
    "verdict": "does_not_stabilize",
    "verdict_text": [
        "No term already in the NVG family makes W = 0 metastable or gives the core rho_c from another source.",
        "(a) Every family potential has W = 0 as a maximum: non-degenerate for the quartic (U'' = -lambda W0^2), degenerate (flat to 4th order, U - U(0) ~ 4 E_vac x^4 ln x < 0) for Migdal-Shifman = trace-anomaly dilaton, a cusp for Frontier-8 with the chiral tilt.",
        "(b) Gauge sector: W = 0 is locally stable only for q_phi B >= lambda W0^2, which costs >= 2.53 rho_c of magnetic energy and gives an anisotropic, non-de-Sitter core; type-II (beta = 2.53) vortices have W = 0 only on a 0.16 fm axis and giant tubes split; no regular monopoles.",
        "(c) The cuscuton does not change U''(0): delta W decouples exactly at W = 0; it cannot freeze the roll.",
        "(d) Cuscuton energy is negative (-rho^2/rho_c); total F <= rho_c/4 (confirmed), p = -F only instantaneously; F(rho_c) = 0, so with rho_c = U_W(0) the cuscuton removes the core energy entirely. ell' at the maximum = 4.40 km.",
        "(e) xi R W^2 cannot stabilise the quartic for any xi (exact inequality); for the Migdal-Shifman dilaton any xi > 0 (including conformal 1/6) creates a minimum but with bounce action <= 0.6-11, lifetime <= ms-s. The minimal one-parameter fix is a sextic deformation with A <= 0.0654, forcing U(0) <= 0.249 rho_c (ell >= 4.41 km, M_crit >= 3.88 M_sun).",
    ],
    "new_parameters": {
        "count_in_verdict": 0,
        "list": [],
        "minimal_parameter_if_one_is_admitted": {
            "count": 1,
            "parameter": "A in U = (W^2 - W0^2)^2 (A + B W^2), A + B W0^2 = lambda/4 (W0, lambda, m_W unchanged)",
            "required_range": "0 < A <= %.5f (U(0) <= %.4f rho_c); A = %.5f with ~1e20 cores" % (ER["a_star"]["a"], ER["a_star"]["U0_over_rho_c"], ER["a_star_with_1e20_cores"]["a"]),
            "natural": False,
            "alternatives_rejected": [
                "xi R W^2 (quartic): impossible for any xi",
                "xi R W^2 (MS dilaton): local minimum for any xi > 0, metastable only at xi ~ 1e35-1e36 which destroys the nuclear W sector",
                "A = lambda/4 with B free: needs m_W = %.0f MeV (x%.2f)" % (ER["b_star"]["m_W_MeV"], ER["b_star"]["m_W_over_NVG"]),
                "pure W^6 add-on: cannot change U''(0)",
            ],
        },
    },
    "consequences_for_cores": consequences,
    "caveats": [
        "Bounce actions are for a test field (gravity of the W field neglected: W0/M_P ~ 3.5e-19); CDL in fixed de Sitter and flat O(4) agree where both apply. For xi ~ 1e35-1e36 the test-field treatment fails; the exclusion there rests on the kinetic-mixing factor K = 1 + 6 xi^2 W0^2/M_P^2, not on B.",
        "B_req uses one core of volume (4 pi/3) ell^3 for t_U = 4.35e17 s with prefactor m^4 (or H^4 for Hawking-Moss); a population factor 1e20 shifts B_req by +46 and A* from 0.0654 to 0.0627. NVG black holes are eternal (evaporation freezes), so any finite lifetime is formally short; t_U is the brief's benchmark.",
        "The Migdal-Shifman log is used down to W ~ 1e-17 MeV (ln(W0/W) ~ 44). This is outside any QCD justification; the conclusion (B = O(1)) only needs lambda_eff >~ 1 at W << W0, which holds for every E_vac in Paper 2's scan.",
        "The xi-coupling sign convention: +(1/2) xi R W^2 in the potential (mostly-plus), R = 12 H^2 in de Sitter; xi = 1/6 is the Weyl-invariant value. Neither sign helps the quartic.",
        "The vortex sector needs a compact U(1) with integer winding, which the bound contract does not declare (NVG_SOURCE_COMPLETE_CONDITIONAL_VORTEX_SECTOR_AUDIT_RU.md); the energies are conditional on that completion. The LLL statement does not need it.",
        "The cuscuton analysis uses its homogeneous reconstruction; its rho_c is not derived from NVG (identified with U_W(0) as in Frontier 15). Any other identification still gives F(rho) <= rho.",
        "Side finding (not used): Frontier 8's O(3) action integrates max(0, V - V_fv); on the same bounce the correct S3/T is 24.5 and 20.6 at T = 225 and 208 MeV instead of 54.2 and 41.3.",
        "A W = 0 vacuum metastable enough for black-hole cores (sextic A*) would also be metastable in the early Universe; the QCD-era recondensation would then proceed by bubble nucleation with S4(T=0) ~ 230, which was not checked here.",
    ],
    "files": {
        "script": "research_notes/session_2026_12_w0_vacuum/structural/structural_w0_audit.py",
        "assembler": "research_notes/session_2026_12_w0_vacuum/structural/build_result.py",
        "numbers": "research_notes/session_2026_12_w0_vacuum/structural/computed_results.json",
        "partials": sorted(p.name for p in HERE.glob("partial_*.json")),
        "declared_before_compute": "research_notes/session_2026_12_w0_vacuum/structural/declared_before_compute.json",
        "run_log": "research_notes/session_2026_12_w0_vacuum/structural/run_full.log",
    },
}
(HERE / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote result.json and computed_results.json")
