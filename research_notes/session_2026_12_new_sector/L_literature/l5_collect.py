#!/usr/bin/env python3
"""Task L: verdicts against the rules fixed in declared.json (written before any download)."""
import json, os, time
here = os.path.dirname(os.path.abspath(__file__))
mt = lambda f: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(os.path.join(here, f))))
S = {
 "file_times": {f: mt(f) for f in ("declared.json", "l1_compare_2d.py", "l2_4d_action_checks.py",
                                    "l2b_4d_action_checks_corrected.py", "l3_mass_inflation_numbers.py", "l4_alt_towers.py")},
 "read": {
  "full_tex": ["2509.19016", "2603.17654", "2404.07058", "2604.27980 (added: the Di Filippo-Kubiznak-Srinivasan paper)"],
  "relevant_sections_tex": ["2602.16773 (Secs. 1, 2, 3.1-3.3 partly, 4, 5)", "2505.09680 (Sec. 2, 3.3, 4)", "2412.02740 (Secs. 3, 5.2, 6, Discussion, App. B)",
                            "2601.01861 (Secs. 1-5)", "2504.07692 (letter + supplement B, C)", "2505.20586 (Model 1 formulas, conclusions)"],
  "grep_and_selected_passages": ["2403.04827", "2412.02742", "2510.25823", "2603.03189"],
  "abstract_only": ["2604.13002", "2603.06786", "2603.24269", "2506.14875"],
  "not_read": ["Colleaux et al. 2017-2019 (earlier 4D non-polynomial theories)", "Frolov 2024 (limiting curvature proof)",
               "proofs that polynomial QT gravities do not exist in D = 4 (Bueno:2019ltp, Moreno:2023rfl)",
               "Kolar et al. 'in preparation' on non-spherical backgrounds"]},
 "Q1a_action_exists": "EXISTS_EXPLICIT (two constructions: 2509.19016 eqs. (1)-(5),(20),(21); 2602.16773 eqs. (55),(63)-(66),(159)-(161))",
 "Q1b_match_with_G_2D_action": {
   "2509.19016": "MATCH for n = 1 and n >= 3 (identity L_n(G) = phi^2 Z_(n)^2d/(2-n), checked n = 1,3..8; 4D densities Z_(3,4,5) checked numerically on spherical data); "
                 "MISMATCH at n = 2: Z_(2) is Gauss-Bonnet, the psi^2 term is absent from h, G's L_2 (with ln R) is not generated",
   "2602.16773": "MATCH for all n including n = 2 (difference at n = 2 is a trivial h4(chi) Horndeski term)",
   "dictionary": "c_n l^(2(n-1)) = (2-n) alpha_n  (2509.19016 eq. (27));  H = 6 h (2602.16773)"},
 "Q1c_background_singularity": {
   "verdict": "ZERO_OVER_ZERO by inspection for both constructions; perturbation theory PARTLY",
   "2509.19016": "denominator D = (WZZ)(W^2) - 2 (W^3)(Z^2) vanishes when W = 0 (Minkowski, dS, FLRW) and on every single-function static metric "
                 "(eta^2 = 2 tau: Schwarzschild, Hayward-type); paper: well defined on spherical backgrounds, quadratic action on maximally symmetric "
                 "backgrounds is that of GR (eq. (30), footnote: provided rational terms do not diverge); other backgrounds 'will be carried out elsewhere'",
   "2602.16773": "lifted psi = R/12 + I_C3/I_C2 - ... is a degree-one non-linear function near flat space; Hayward action contains ln(lifted psi)",
   "computed_here_pointwise": "l2/l2b: Schwarzschild-like point: first-order term of Z_(3) not additive; Hayward-like point: limit of Z_(3) depends on direction; "
                              "FLRW-like point: rational terms of Z_(3,4,5) analytic to second order for generic directions; maximally symmetric point: O(eps^3); "
                              "flat point, 2602.16773 lift: P not additive, L2 ~ eps^2 ln eps with non-Gauss-Bonnet coefficient",
   "consequence_by_declared_rule": "for the tower GH exactly (c_2 = 1) the only explicit 4D action (2602.16773) has no perturbation theory around Minkowski: "
                                   "row 1 of the round-3 decision table applies to the known actions; not proven for all possible lifts (the papers stress the lift is not unique)"},
 "Q1d_hayward": {"2509.19016": "NO (stated explicitly, text after eq. (50))", "2602.16773": "YES (Sec. 4.1, eqs. (157)-(161))",
                 "2403.04827/2412.02740/2505.09680": "YES for odd D >= 5 only"},
 "Q2_perturbations": "NOT_FOUND_IN_PAPER for non-spherical gravitational perturbations and FLRW perturbations of the 4D metric theories; "
                     "CLAIM with one formula for maximally symmetric backgrounds (2509.19016 eq. (30)); scalar-tensor tower: computed in 2505.20586 "
                     "(q_s = 0, c_t^2 = (a^4 - 7 a_m^4)/(a^4 + a_m^4)); C4 stays OPEN with FAIL risk",
 "Q3_inner_horizon": {"Frolov-Zelnikov 2601.01861": "MISQUOTED in round 3 ('no instability'): f_A = f_C f_D/f_B diverges as x -> 0; suppression only if l ~ Planck length",
                      "Di Filippo-Kubiznak-Srinivasan": "CONFIRMED in content, arXiv:2604.27980; the listed 2404.07058 is a different paper (Di Filippo-Kolar-Kubiznak, inner-extremal)",
                      "status_in_literature": "open (2604.27980 abstract and conclusions)"},
 "Q4_cosmology": "k = +1 bounce on the Hayward characteristic function is in the literature (2505.09680 Sec. 2.3; 2509.19016 eqs. (58),(59)); "
                 "k = 0: de Sitter past for Hayward, bounce needs a multi-valued h (2603.17654)",
 "Q5_selection": "NO_SELECTION_PRINCIPLE (couplings 'completely free', 2509.19016 after eq. (21)); C7 stays FAIL; rotating solutions and neutron stars: NOT_FOUND in the 13 papers",
}
json.dump(S, open(os.path.join(here, "l_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(S["file_times"], indent=1))
