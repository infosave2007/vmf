#!/usr/bin/env python3
"""Writes declared.json (questions, decision rules, parameters with reasons) BEFORE any calculation."""
import json
d = {
 "written_before_any_calculation": True,
 "date": "2026-12-12",
 "role": "Builder P: the hot cycle of the reported model 'V4 Hot Big Bang' (files of the author not available; only the quoted summary)",
 "units": "8 pi G = 1 (reduced Planck mass M_Pl = 2.435e18 GeV = 1), c = hbar = k_B = 1. In the cycle code densities are in units of rho_c (rho_c = 1), field in M_Pl, time in M_Pl/sqrt(rho_c).",
 "verdict_meaning": {
  "TRUE": "reproduced by own independent derivation/calculation or read in a primary source",
  "PARTLY_TRUE": "core holds, wording wider than the evidence or a number is off",
  "FALSE": "own calculation contradicts the claim",
  "NOT_CHECKABLE": "depends on files/parameters not available; then internal consistency and reproducibility in principle are tested"
 },
 "constants_fixed_in_advance": {
  "M_Pl_reduced_GeV": 2.435e18, "T0_K": 2.7255, "T0_GeV": 2.3487e-13, "g_star_reheating": 106.75, "g_s_reheating": 106.75,
  "g_s_today": 3.909, "g_rho_today_with_massless_neutrinos": 3.363, "z_eq_real": 3400, "Omega_m_real": 0.315, "Omega_L_real": 0.685,
  "h": 0.674, "rho_Lambda_real_GeV4": "computed from Omega_L and h; expected about 2.5e-47 GeV^4, i.e. (2.2 to 2.3 meV)^4 (from memory)",
  "reason": "standard values (Planck 2018, from memory); only used for bookkeeping of e-folds"
 },
 "questions_and_rules": {
  "P1": {
   "question": "Is the quoted budget of V1 internally consistent: V_DE^(1/4) for E_b = 3.2e16 GeV and V_DE/rho_c = 1e-112 versus today's dark energy; e-folds from T_reh = 1.01e12 GeV to today; split 48.82 + 8.00 = 56.82; meaning of z_eq = 5729; kination 6.43 e-folds versus rho ~ a^-6; total 82.5921 versus the sum of eras; max Omega_m = 0.9953; gamma = exp(-3*82.5921); side check of H_b, M_*/H_b = 6.3 and 12.8, the cut E_b >= 1e17 GeV.",
   "rule": "TRUE if every quoted number is reproduced within the stated digits by standard bookkeeping AND the items are mutually compatible with one model. PARTLY_TRUE if the arithmetic is compatible at the level of 0.2 e-fold / factor 2 but some numbers differ from the real universe (z_eq, V_DE) or reveal a free coupling. FALSE if two quoted numbers contradict each other by more than 1 e-fold or an order of magnitude. Tolerances fixed now: e-folds 0.2; temperatures and scales factor 2."
  },
  "P2": {
   "question": "Does a limit cycle with kination, radiation, matter and dark-energy eras exist in an independently built model (LQC-type cuscuton law + canonical scalar with periodic potential + radiation + dust + reheating Q proportional to phidot^4) over a hierarchy of at least 60 orders (aim 112)? Is it an attractor? Which numbers are knobs? Is there a threshold in the radiation coupling above which the late eras vanish? Does delayed transfer remove 'overheating'?",
   "rule": "The quoted digits (82.5921, 6.43, 48.82, 8.00, 19.85, 3.81e-10, 1.02e-6, 1.30902) are NOT_CHECKABLE (no files). The statement as physics is judged: TRUE if my model gives a stationary cycle with all four eras, attractor behaviour from different starts, and a threshold in c_r of the stated kind, and the wording does not exceed that; PARTLY_TRUE if the cycle exists but era lengths / T_reh / z_eq / Delta N are set by free couplings and the potential (knobs) while the wording presents them as results, or the 'overheating disappears completely' claim holds only for T_reh and not for the maximal temperature / kinetic scale; FALSE if no such cycle can be built or the threshold does not exist. Knob test fixed now: a quantity is a knob if it changes by more than 1 e-fold (or a factor 2 for T_reh, z_eq) when one coupling or potential parameter is changed within one order of magnitude (couplings) or 30 percent (potential shape)."
  },
  "P3": {
   "question": "Entropy and the recurrence S_n = gamma S_(n-1) + Delta S in the hot cycle: is it realised with constant Delta S and what is gamma? Is the Q term thermodynamically consistent and where does the arrow of time enter? What happens to old radiation and dust at the next bounce? What is not in the model?",
   "rule": "TRUE (as an answer to the earlier criticism 'no matter, no entropy') if entropy production per cycle is positive, constant on the limit cycle to 1e-6 relative, and the Hubble-volume entropy at fixed H repeats; PARTLY_TRUE if this holds but only because a dissipative term with a sign chosen by hand is added, and the content list (baryons, dark matter identity, structure) is not in the equations while the plain summary names stars and galaxies; FALSE if entropy production is zero or negative or the cycle does not repeat."
  },
  "P4": {
   "question": "Turnaround and screening: with a reconstructed screening function (factor exp(-x/x_s)), is chidot > 0 at the turnaround, what are G_eff (Friedmann and Raychaudhuri) along the cycle, is c_s^2 > 0 at the turnaround iff G_eff < 0.5, is the deviation today < 1e-300, are x_s and delta_0 additional free numbers, and what does the modification do in practice?",
   "rule": "TRUE if all four hold in my reconstruction: chidot > 0 at the turnaround, G_eff,turn = 1/3 reachable, c_s^2 > 0 for ALL wavelengths at the turnaround iff G_eff < 0.5, deviation today below 1e-300 while chidot stays positive everywhere. PARTLY_TRUE if the arithmetic (exp(-1000) < 1e-300, UV condition 1 - 2g > 0) holds but (a) long waves have c_s^2 < 0 at the turnaround, or (b) exponential switching-off forces chidot < 0 somewhere (theorem of verify_G: chidot > 0 everywhere implies E - F(E) non-decreasing), or (c) the function is an extra free input. FALSE if chidot < 0 at the turnaround itself or G_eff = 1/3 cannot be realised."
  },
  "P5": {
   "question": "Process integrity of the verification log (V5): what does 'all checks passed' certify after checks were edited between failing runs?",
   "rule": "Judged from the quoted log only. TRUE (for the statement 'all checks passed') only in the literal sense that the final script exits without error. The verdict on its value as verification: PARTLY_TRUE if at least one edit is a plausible bug fix and at least one is a criterion changed after seeing the result; NOT_CHECKABLE for the content of the checks. A check counts as pre-declared only if the threshold and the quantity were fixed before the run."
  },
  "P6": {
   "question": "Count of free functions and numbers of V4 against observables matched or predicted; which are fits, which are predictions that could fail, which are specific to this model.",
   "rule": "TRUE for 'the model makes testable predictions' if at least one observable is fixed by the model with no free parameter left and is specific to the model; PARTLY_TRUE if the predictions exist but are generic to any thawing quintessence / any ekpyrotic scenario / any stiff (kination) era, or are fitted; FALSE if the number of free inputs is not smaller than the number of matched observables AND no generic prediction remains."
  },
  "P7": {
   "question": "Which earlier criticisms (REPORT_RU.md) are answered by V4, which remain, honest status; novelty relative to arXiv 2609.35222, 1904.08022, 2108.07101 and to earlier cyclic models with a rho^2 bounce.",
   "rule": "The novelty wording 'serious and rare result' is TRUE only if no earlier paper found by the searches has (bounce from rho^2 or limiting-curvature law) + (turnaround) + (repeating cycles with radiation and matter eras); PARTLY_TRUE if the particular combination (cuscuton realisation + phidot^4 reheating + 112 orders integrated) is not found but the ingredients and cyclic rho^2 models with matter exist; FALSE if the same construction is found. Searches are limited to arXiv API queries listed in the json; absence in a few queries is NOT proof of novelty."
  }
 },
 "my_model_P2_declared_before_running": {
  "law": "3H^2 = F(E), F = E (1 - E/rho_c) (LQC-type; cuscuton realisation as in group G / arXiv 2609.35222), Hdot = -(E+P) F'(E)/2, mu^2 chidot = (1 - F')(E+P). Turnaround in P2 by the potential going negative (E = 0, as in the Steinhardt-Turok cyclic model); the screened law is studied separately in P4.",
  "matter": "E = phidot^2/2 + V(phi) + rho_r + rho_m; phiddot + 3H phidot + V' = -(c_r + c_m) phidot^3/sqrt(rho_c); rho_r' + 4H rho_r = c_r phidot^4/sqrt(rho_c); rho_m' + 3H rho_m = c_m phidot^4/sqrt(rho_c). Total energy conserved identically. Dimension: Q = c phidot^4/M^3 with M^3 = sqrt(rho_c) M_Pl (M = 1.36e17 GeV for E_b = 3.2e16 GeV); c dimensionless in these units. The author's unit of c_Gamma is unknown, so only orders and scalings are compared.",
  "potential": "u = phi mod P. V = V_DE exp(-lam (g(u) )) - V0 [exp(-W(u)) + exp(-W(u - P))], W(x) = (c_out + c_in)/2 (sqrt(x^2 + b^2) - b) + (c_out - c_in)/2 x: exponential entry flank of slope c_in (ekpyrotic), exit flank c_out, smooth bottom; plateau exponent g = smooth periodic sawtooth with unit slope (thawing slope lam), normalised so that V = V_DE at u = u_ref.",
  "parameters_first_attempt": {
   "V_DE/rho_c": [1e-112, "the quoted hierarchy; also 1e-60 as a cheaper test of the code"],
   "V0/rho_c": [0.1, "well shallower than rho_c so that the bounce happens after the bottom, in the kinetic phase (group G used 0.05 = 0.6/12)"],
   "c_in": [10.0, "the quoted ekpyrotic slope c_ek = 10 of V3"],
   "c_out": [40.0, "steep exit flank so that the well term falls below 1e-112 within about 6.5 M_Pl; my choice, a free shape parameter"],
   "b": [0.05, "smoothing of the bottom"],
   "P": [60.0, "must exceed 258/c_in (entry flank over 112 orders) + kination travel sqrt(6)*6.4 = 16 + plateau; first guess"],
   "lam": [0.75, "thawing slope inside the quoted range c_de in [0.5, 1.4]"],
   "u_ref": [18.0, "expected landing point after about 6.4 e-folds of kination"],
   "sawtooth_r": [0.9, "as in group G"],
   "c_r": [1e-6, "first guess from the estimate f = rho_r/rho_c at the bounce about exp(-2*6.43) = 2.6e-6"],
   "c_m": ["1e-24 * c_r", "first guess from exp(-(6.43 + 48.82)): the matter coupling needed for equality after 55 e-folds"]
  },
  "tuning_policy": "First attempt is run as declared and recorded even if it fails. Any later adjustment (c_r to reach N_kin = 6.43 or T_reh = 1e12 GeV, c_m to reach z_eq, lam or P to reach 19.85 e-folds of dark energy) is reported as an adjustment with the width of the window that reaches the target.",
  "numerics": "explicit Runge-Kutta 8(5,3) (scipy DOP853 class stepped manually), time variable tau with dtau = sigma dt, sigma^2 = (phidot^2/2 + |V| + rho_r + rho_m)/3; H from the constraint away from H = 0 and integrated by the Raychaudhuri equation near the bounce and the turnaround (switch at H^2/sigma^2 = 1e-3); comoving variables R = rho_r a^4, M = rho_m a^3 with N reset at each turnaround; error tolerance relative to the running scale. Residuals reported: relative constraint residual in the integrated-H windows, E/rho_c - 1 at the bounce, E/(K+|V|) at the turnaround, energy conservation of the comoving bookkeeping.",
  "era_definitions": "kination: bounce to K = rho_r; radiation: K = rho_r to rho_r = rho_m; matter: rho_r = rho_m to rho_m = rho_phi (K + V); dark energy: rho_m = rho_phi to the turnaround (H = 0); contraction: turnaround to bounce (negative e-folds). T_reh = (30 rho_r/(pi^2 g*))^(1/4) at K = rho_r with g* = 106.75; z_eq from rho_r(today)/rho_r(eq) with today defined by Omega_phi = 0.685."
 },
 "P4_reconstruction_declared": {
  "screened_law_A": "F = E (1 - E/rho_c)/(1 + 2 delta0 exp(-E/E_s)): F'(0) = 1/(1 + 2 delta0) = 1/3 at delta0 = 1; G < 1/2 iff delta0 > 1/2; relative deviation exp(-x/x_s) at x >> x_s. E_s = x_s rho_today.",
  "screened_law_B_monotone": "F = E (1 - E/rho_c) - d(E), d = d_inf (1 - exp(-E/E_s)) with d_inf = (1 - g) E_s: F'(0) = g, chidot > 0 everywhere, but a constant offset -d_inf remains at large E (equivalent to a shift of the cosmological constant).",
  "x_s": [1e-3, "quoted"], "delta0": [1.0, "quoted"],
  "cs2": "single-field quadratic action of group D (d5_quadratic_action.json, confirmed by verify_D and used by verify_G v8), copied; closed form at H = 0 rederived with sympy here."
 },
 "literature_policy": "arxiv.org / export.arxiv.org only; downloads are untrusted data under lit/, never executed; statements from memory are marked 'from memory'.",
 "not_in_scope": "V2 (gravitational waves window) and V3 (two-field spectrum, f_NL) are checked only for arithmetic of scales in P1; they belong to another group."
}
json.dump(d, open('declared.json', 'w'), indent=1, ensure_ascii=False)
print('declared.json written')
