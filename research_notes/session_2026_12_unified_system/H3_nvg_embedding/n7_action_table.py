#!/usr/bin/env python3
"""N7. Sector list of the unified action and the table of NVG elements (data only; numbers read from n1..n6)."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; J = lambda n: json.load(open(next(H.glob(n+"_*.json"))))
n1, n2, n3, n4, n6 = J("n1"), J("n2"), J("n3"), J("n4"), J("n6")
sectors = [
 ["gravity", "R/2", "GR, established", "M_Pl = 2.435e18 GeV", 0],
 ["cuscuton", "-mu^2 sqrt(2 X_Psi) - U(Psi)", "form assumed; U derived from the chosen law rho(x) (V9)", "rho_c = (2.2e16 GeV)^4 chosen; delta0 free; x_s fitted", 3],
 ["phi", "-(d phi)^2/2 - V(phi)", "assumed shape; V_DE fitted", "well 0.25 rho_c, plateau 1.16e-111 rho_c", 8],
 ["chi", "-F(phi)(d chi)^2/2", "assumed; delta fitted to n_s", "chi rms 5.1e-4 M_Pl at the pivot", 3],
 ["reheating", "Q = c phidot^4 S(theta), c_r(chi), c_m ~ c_r^(3/4)", "assumed; f_mat and g fitted (H2 may replace it)", "c_r = 3e-8, f_mat = 2.5e-24, g = 0.36", 4],
 ["damping of chi", "mass and friction 30 H0 for 24<phi<33", "assumed", "30 H0", 2],
 ["standard matter", "L_SM + dark matter + baryon asymmetry", "established / inserted by hand", "measured", None],
 ["nuclear effective model (replaces QCD below 1 GeV, not added to it)", "-F^2/4 + (dW)^2/2 + W^2(d theta - q A)^2/2 - lambda(W^2-W0^2)^2/4 + Nbar(i D - g_s W)N - g_w A J  (signature +---)", "postulated; masses 939 and 782.6 MeV put in by g_s and q", "W0 = 859 MeV", 5],
]
el = [
 ["W0 = 859 MeV", "COMPATIBLE", "as scale of f it is short by %.1e" % n1["window_f"]["ratio_lower_to_W0"]],
 ["lambda = 1.05", "COMPATIBLE", "same number as a lock of the radial mode works only for f > 8.4e15 GeV"],
 ["rho_c^NVG as vacuum energy of QCD", "EXCLUDED", "%.0f times the bag for Tc=156.5 MeV, %.0f times sum rules, %.1f times the largest lattice value" % (n2["C_two_phase"]["rho_c_over_that_bag"], n2["QCD_check"]["ratio_rho_c_to_sum_rule"], n2["QCD_check"]["ratio_rho_c_to_Bali"])],
 ["theta as chi with f=W0", "EXCLUDED", "rms phase %.1e rad" % n1["phase"]["theta_rms_pivot_f=W0"]],
 ["form W exp(i theta) with new f", "RELABELLING", "window f = 8.4e15..4.6e17 GeV; W(phi) by hand over 56.5 decades"],
 ["vector A_mu, 782.6 MeV", "COMPATIBLE", "mass set by definition of q; eats theta"],
 ["l = 2.2017 km", "EXCLUDED in the same sector", "needs a density %.2e times lower" % n4["N4"]["density_ratio"]],
 ["M_crit = 1.9369 M_sun", "EXCLUDED in the same sector", "bounce density gives %.2f g if Hayward applied" % n4["N4"]["bounce"]["M_crit_g"]],
 ["regular core as an object", "NOT DERIVED", "stress of the cuscuton inside bodies equals the cosmic value"],
 ["nuclear RMF block", "COMPATIBLE", "fails saturation by 140 MeV per baryon on its own"],
 ["cuscuton clock Psi", "ENTERS", "advance %.4f M_Pl per cycle" % n6["DeltaPsi_main"]],
 ["linear recurrence of the fibre loop", "ENTERS as bookkeeping, EXCLUDED as memory", "gamma = %.2e against 0.88..0.9995" % n6["entropy"]["gamma=exp(-3dN)"]],
 ["qdeco-bench", "COMPATIBLE", "no term in the action"],
]
o = {"sectors[name,term,status,scale,free_numbers_approx]": sectors, "NVG_elements": el, "free_functions_before_matter": ["V(phi)", "U(Psi)", "F(phi)", "c_r(chi)", "S(theta)"], "NVG_numbers_that_set_a_cosmological_quantity": 0}
(H/"n7_action_table.json").write_text(json.dumps(o, indent=1, ensure_ascii=False)); print(json.dumps(o, indent=1))
