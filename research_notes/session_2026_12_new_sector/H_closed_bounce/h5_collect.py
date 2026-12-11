#!/usr/bin/env python3
"""H step 5: collect the verdict by the rule of declared.json and the GH-vs-GC anchor table -> summary.json."""
import json
import math
import os
import time
from pathlib import Path

D = Path(__file__).parent
L = lambda n: json.loads((D / n).read_text())
h1, h2, h3, h3b, h4 = L("h1_derivation.json"), L("h2_cosmology.json"), L("h3_ball.json"), L("h3b_ltb_refine.json"), L("h4_stability.json")
sc = h2["A_scan"]
cond_a = bool(h1["FLRW_all_residuals_zero"] and sc["n_other"] == 0 and sc["n_two_roots"] == sc["n_bounce_plus_turnaround"]
              and sc["n_k_above_gmax_but_roots"] == 0 and sc["n_k_below_gmax_but_no_roots"] == 0 and sc["min x_bounce - (1+f_r)/2"] > 0)
supK = max(list(h2["B_sup_ell4K_over_all_x"]["values"].values()) + [r["sup ell^4 K on the run"] for r in h2["B_ode"]])
cond_b = bool(supK <= 24 + 1e-9)
uni = h2["C_our_universe"]
cond_c = all(u["rho_bounce_over_rho_Planck"] < 1 and u["T_bounce_over_T_Planck"] < 1 and u["Hdot>0 at H=0 (x_b > 1)"] for u in uni.values())
verdict = "PASS" if (cond_a and cond_b and cond_c) else "FAIL"
balls = h3["a_bound_ball_table"]
baby = "OSCILLATING_BALL" if all(b["a_max after bounce / a_max before"] == 1.0 for b in balls) else "LARGE_UNIVERSE"

hbarc_GeV_m = 197.3269804e-18
ell_m = h2["constants"]["ell_km"] * 1e3
H_cap_GeV = hbarc_GeV_m / ell_m
H_GR_EW = 1.66 * math.sqrt(106.75) * 160.0 ** 2 / h2["constants"]["T_Planck_GeV"]
n_b0 = 0.2505                                                     # baryons per m^3 today (eta = 6.1e-10, n_gamma = 410.7 cm^-3; memory)
content = {}
for OmK, u in uni.items():
    content[OmK] = {"total baryons of the closed universe": 2 * math.pi ** 2 * u["R_K0_m"] ** 3 * n_b0,
                    "total entropy k_B": u["total_entropy_today_kB (2 pi^2 R_K0^3 s_0)"]}
ball10 = next(b for b in balls if b["M_sun"] == 10.0 and b["R0/M"] == 5.0)
summary = {
    "task": "H_closed_bounce",
    "verdict_by_declared_rule": verdict,
    "conditions": {"a_existence_uniqueness": cond_a, "b_curvature_bounded": cond_b, "sup ell^4 K found": supK, "c_subPlanckian_for_listed_Omega_K": cond_c},
    "baby_universe_statement": baby,
    "equations (derived, h1)": h1["GH_equations (ell = 1)"],
    "existence_thresholds (own, h2)": h2["A_existence_thresholds"],
    "our_universe (h2)": {k: {q: u[q] for q in ("R_K0_Gly", "a_0/a_b", "curvature_radius_at_bounce_km", "T_bounce_GeV", "T_bounce_over_T_Planck",
                                               "x_bounce = rho_b/rho_c", "rho_bounce_over_rho_Planck", "duration_i_t_core_us = 1/sqrt(Hdot_b)",
                                               "duration_ii_t_above_rho_c_us", "duration_iii_1/H_max_us", "efolds_x>1_after_bounce (g: 106.75 -> 61.75)",
                                               "data_status_from_repo (verify_horizon/REPORT_RU.md, constraints quoted there from memory)")} for k, u in uni.items()},
    "Planck_threshold (h2)": h2["C_Planck_threshold"],
    "ring_numbers (h2)": h2["D_ring_numbers"],
    "expansion_rate_cap": {"H_max = c/ell in GeV": H_cap_GeV, "GR H at T = 160 GeV (1.66 sqrt(g*) T^2/M_P), GeV": H_GR_EW, "ratio": H_GR_EW / H_cap_GeV,
                           "reading": "above ~300 MeV the expansion rate is capped at c/ell; departure from equilibrium driven by expansion is much weaker than in GR. "
                                      "Lifting the temperature ban does not by itself restore electroweak baryogenesis or leptogenesis; not computed."},
    "balls (h3)": [{q: b[q] for q in ("M_sun", "R0/M", "E", "R_min_km", "x_bounce = rho_b/rho_c", "rho_b/rho_Planck", "tau r_plus -> r_minus (us)",
                                      "tau r_minus -> bounce (us)", "full period (s)", "a_max_km", "a_min/ell", "closed FLRW: chi_0 (rad)",
                                      "accelerated (x > 1/2) e-folds on each side of the bounce = ln(2 x_b)/3", "EF: slope * kappa_minus (must be 1)",
                                      "kappa_minus/kappa_plus")} for b in balls],
    "causal_structure (h3)": {
        "inward": "v (ingoing Eddington-Finkelstein time of the original exterior) is finite at r_+, r_- and at the bounce: the bounce lies inside the domain of dependence of the original universe",
        "outward": "on the way out v diverges as (1/kappa_-) ln(1/(r_- - R)): slope*kappa_- = %.6f..%.6f over the table. The re-expanding ball crosses the v = +infinity surface r = r_-, "
                   "i.e. the Cauchy horizon of the original exterior (derived from the diagram; the divergence is computed)" % (
                       min(b["EF: slope * kappa_minus (must be 1)"] for b in balls), max(b["EF: slope * kappa_minus (must be 1)"] for b in balls)),
        "beyond": "by analytic continuation (Birkhoff, same M) the ball re-emerges from a white-hole horizon into another asymptotically flat Hayward exterior of the SAME mass, reaches the "
                  "SAME R0 and recollapses: an oscillating ball, period in the table. Reissner-Nordstrom-like diagram: from memory (Novikov 1966, Boulware 1973), not re-read.",
    },
    "baby_universe_needs": {
        "ball 10 Msun": {"baryons": ball10["baryons in the ball"], "entropy at 10 k_B per nucleon (ring-note assumption)": 10 * ball10["baryons in the ball"]},
        "our closed universe": content,
        "minimal closed universe of GH": h2["A_existence_thresholds"],
        "list": ["net growth of a_max (classical GH gives exactly 1: the solution is time-symmetric about the bounce)",
                 "creation of ~1e25 times more baryons and ~1e34 times more entropy than the ball carries",
                 "survival of the Cauchy-horizon crossing (task I)",
                 "an exterior that is not Hayward-with-mass-M: by Birkhoff the region outside the ball is always the same-M vacuum; a full closed universe (chi_0 = pi, no exterior) cannot be reached continuously from a ball with chi_0 < pi/2",
                 "the closed-universe analogue of a ~10 Msun ball is the SMALLEST closed universe GH admits (9.13 Msun of dust or 5.1e58 k_B of radiation), not a large one"]},
    "E0_and_unbound (h3)": h3["c_E0_and_unbound"],
    "Planckian_bounce_needs (h3)": h3["a_Planckian_bounce_needs"],
    "LTB_shell_crossing (h3, h3b)": {"h3": [{q: o[q] for q in ("R0/M", "earliest bounce (us) / shell s", "bounce time of the surface (us)", "first shell crossing")} for o in h3["d_LTB_shell_crossing"]],
                                     "resolution_check": h3b},
    "stability (h4)": h4["verdict_part4"],
    "GH_vs_GC": {
        "GH + closed bounce keeps": ["A1 rho_c = U_W(0)", "B1 ell = 2.2017 km", "B2 M_crit = 1.9369 Msun", "exterior tests (C3) and B11 (ring/shadow shift 1.7e-3, same for both towers)",
                                     "C5 (c_T today, BBN: same)", "bounded curvature 24/ell^4 in vacuum, in FLRW of any k and in the ball", "power series convergent on the whole solution (no branch point)",
                                     "B5, B6, C1 spin anchors only as numbers of the Hayward metric (rotating solutions of the tower unknown)"],
        "GH + closed bounce loses": ["B4 T_max = 290-309 MeV as the maximal temperature (it becomes the temperature where H saturates)", "B10 bounce duration 14.7 us",
                                     "A9/C4 bounce exactly at rho_c (criterion C1 as worded: FAIL)", "B3 M_baby = 0.7455 Msun (no static bubble; no fixed baby mass)", "B7 2.2956 Msun",
                                     "the bounce exists only for Omega_K < 0 and its temperature is set by Omega_K (an initial condition), not by the action"],
        "GC keeps": ["A1", "B1", "A9 law", "B4 T_max (closed universe: 1 - x_b = %.1e .. %.1e)" % (min(v["1 - x_bounce (GC)"] for v in h2["E_GC_closed_universe"]["values"].values()),
                                                                                              max(v["1 - x_bounce (GC)"] for v in h2["E_GC_closed_universe"]["values"].values())),
                     "B7 2.2956 Msun", "B10 14.7 us", "B11", "C4", "C5", "bounce for any k (flat included)"],
        "GC loses": ["B2 1.9369 Msun and the Hayward core", "bounded curvature (ell^4 K ~ 468 u^4)", "principal sheet: every bounce passes the branch point of h at rho_c/2 (extra prescription)",
                     "ghost window rho_c/2 < rho < rho_c in the scalar-tensor realisation"],
        "common failures": ["C4: scalar-tensor realisation unstable (G_S = 0, c_T^2 < 0); metric realisation unknown", "C7: the tower is an infinite set of numbers chosen by hand", "inner horizon kappa_-/kappa_+ > 1"],
    },
    "what_failed_plainly": [
        "criterion C1 of the BRIEF as worded (bounce at rho_c) is NOT met on GH: the bounce is at 1e45-1e48 rho_c for the listed Omega_K",
        "a flat or open universe still has no bounce on GH; the bounce needs Omega_K < 0, which the repo's quoted constraints disfavour (-0.002: 1.4 sigma Planck+BAO, 3.9 sigma DESI DR2+CMB; -0.01: 5.6 and 11 sigma)",
        "in the scalar-tensor realisation every GH bounce lies inside the c_T^2 < 0 window",
        "the re-expansion of a ball lies beyond the Cauchy horizon of the original exterior",
        "an inhomogeneous dust ball develops a shell crossing about 11 us after its first (central) bounce",
        "unbound (E > 0) balls and k < 0 universes reach infinite density in finite proper time (bounded curvature)",
        "no large baby universe: classical GH returns the same ball with the same mass",
    ],
    "file_times_utc": {p.name: time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(os.path.getmtime(p))) for p in sorted(D.iterdir()) if p.name != "summary.json"},
}
(D / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps({k: summary[k] for k in ("verdict_by_declared_rule", "conditions", "baby_universe_statement", "expansion_rate_cap", "baby_universe_needs", "file_times_utc")}, indent=1, default=float))
