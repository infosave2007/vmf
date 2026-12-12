# Writes declared.json BEFORE any calculation of the verifier group verify_K_observables.
import json, datetime
d = {
 "group": "verify_K_observables (adversarial verifier of builder K_observables)",
 "written_before_any_calculation": True,
 "date": "2026-12-12",
 "verdict_scale": {
  "TRUE": "reproduced by my own independent derivation/calculation or read by me in a primary source",
  "PARTLY_TRUE": "core holds, wording wider than evidence or a number off / a convention / a scan point",
  "FALSE": "my calculation or a primary source contradicts the claim",
  "NOT_CHECKABLE": "depends on files or parameters not available; only internal consistency tested"
 },
 "confirmation_rule": "A builder verdict is CONFIRMED only by a different route: my own equations and code (no import of builder code), different variables or integrator, different potentials/parameters for every qualitative statement, my own re-fetch and reading of decisive sources. Every decisive number is recomputed. Two-sided: I record where the builder is harsher than the evidence and where softer. If the reported model's claim is right I say so.",
 "overall_rule": "CONFIRMED if all seven builder verdicts survive and no decisive number of the builder is off by more than the tolerances below. CONFIRMED_WITH_CAVEAT if verdicts survive but at least one decisive number, attribution or wording of the builder has to be corrected or weakened. NOT_CONFIRMED if at least one builder verdict has to change.",
 "constants": {"M_Pl_reduced_GeV": 2.435e18, "T0_K": 2.7255, "kB_GeV_per_K": 8.617333e-14, "Omega_gamma_h2": 2.473e-5,
   "g_star_reh": 106.75, "g_s_today": 3.909, "GeV_to_Hz": 1.519267e24, "A_s": 2.1e-9, "Omega_m": 0.315,
   "reason": "standard values; same M_Pl convention as the law 3H^2 = rho(1 - rho/rho_c) with 8 pi G = 1"},
 "questions": {
  "Q1": {
   "what": "GW peak frequency and amplitude; BBN bound and lower limit on T_reh; trust at the peak; detectors",
   "my_route": [
     "A. stiff matter on both sides of the LQC bounce, a^6 = a_b^6 (1 + 3 rho_c t^2). Variable mu = a h, time variable x = sqrt(3 rho_c) t (cosmic, not conformal). Two-polarisation energy spectrum from Bogoliubov beta obtained by Wronskian projection on exact Hankel H_0 solutions of the kination asymptotics with eta_eff = 1/(2 a H) (not the adiabatic number estimator). Cross-check by the adiabatic estimator at late time.",
     "B. scalar field with my own ekpyrotic well V = -V0/(exp(c phi) + exp(-q phi)) in the LQC law, integrated with the Hdot equation Hdot = -(1/2) phidot^2 (1 - 2 rho/rho_c) (no sign switching). Parameters: eps = c^2/2 in {18, 50}; q in {4, 10}; depth |V_min|/rho_c in {1e-4, 1e-2, 0.3}. Reason: different potential shape and different depths than the builder (exponential switched off at 1e-3 and 0.1; his 0.5 case ran off the grid), to test whether the peak position/height depends on the pre-bounce history.",
     "k grid: k/(a_b sqrt(rho_c)) log spaced from 0.02 to 30 (wider than the builder's 0.01 to 6 so that a peak cannot sit at the grid edge).",
     "Transfer: instant reheating when rho_kin = (pi^2/30) g T_reh^4; entropy conservation; Omega_GW,0 h^2 = Omega_gamma h^2 (g_reh/2)(g_s0/g_s,reh)^(4/3) dOmega_GW/dlnk at reheating.",
     "BBN: own derivation rho_GW/rho_gamma <= (7/8)(4/11)^(4/3) Delta N_eff, hence integral of Omega_GW h^2 over ln f <= 5.62e-6 Delta N_eff; compare with Caprini-Figueroa and with Planck's Delta N_eff < 0.30 (re-read). T_reh,min from the scaling Omega ~ T_reh^(-4/3), verified numerically at a second T_reh.",
     "Simple formulas tried in order to reproduce the quoted 5.18 GHz and 2.23e-11 (stated as reverse engineering, each candidate listed with its mismatch)."],
   "tolerances": "f reproduced: within 2%. Peak position 'different from 5.18 GHz' if more than factor 2 in all variants. Amplitude: 'agrees' within factor 3, 'order of magnitude' within factor 10, 'off by two orders' if more than 100 in all variants.",
   "decision": "Builder PARTLY_TRUE confirmed if 5.18 GHz is a Hubble-scale frequency, my peak is more than a factor 2 higher in frequency, my peak amplitude is between 3 and 100 times the quoted one in at least one reasonable variant, and T_reh,min from the integral is more than 3 times 2.20e8 GeV. If all my variants give more than 100 times the quoted amplitude, the builder is softer than his own declared rule (I say so). If within a factor 3, the builder is harsher and the claim is right."
  },
  "Q2": {
   "what": "origin of 7.70e14 GeV; 'from pulsars'; window; E_b >= 1e17 GeV",
   "my_route": "Arithmetic by hand in a script. Re-fetch and read 1007.3503 (bound M_* <~ sqrt(alpha) M_Pl and which data bound alpha), 1311.7144 (what pulsars constrain), 1711.08845, 1304.5795 (Crab bound on a universal scale).",
   "decision": "Builder PARTLY_TRUE confirmed if arithmetic holds to 1% and my reading finds that 1e-7 is a Solar System PPN number (alpha_2) rather than a pulsar result on M_*, and that the Crab bound applies only to a universal scale. Builder harsher if a pulsar paper does state M_* < about 1e15 GeV."
  },
  "Q3": {
   "what": "f_NL map, width of regions, prediction or scan point",
   "my_route": [
     "Own delta N code, own model, different conversion mechanism than the builder (he: tilt V1 chi G(phi) with kinetic coupling W(phi)). Mine: canonical fields (phi, chi), GR contraction, conversion by reflection off a repulsive wall in the kinetic phase (class of Lehners, Renaux-Petel): V_rep = V_r F(d), d = (phi - phi_w) cos(gamma) + chi sin(gamma).",
     "Wall forms: Wa F = 1/d^2; Wb F = 1/sinh^2(d); Wc F = exp(-d/w) (null test: I predict analytically zero conversion for a planar exponential wall in a pure kinetic phase, because a chi shift equals a tangential shift plus a rescaling of V_r, and a rescaling of an exponential is a normal shift; to be confirmed or refuted numerically).",
     "Code check by symmetry: for a planar wall in the pure kinetic phase N(delta chi) must equal C(ln V_r + const * delta chi); N_s from the chi stencil is compared with dC/dlnV_r.",
     "Map 1 (pure kinetic, no c dependence by construction): wall angle gamma from 0.15 to 1.35 rad (13 values) times ln V_r over 6 e-foldings of V_r (13 values), for Wa and Wb.",
     "Map 2 (analogue of (c_ek, A_turn)): ekpyrotic exponential V_ek = -V0 exp(c phi)... with smooth switch-off, c in {6,...,14} (9 values, contains 10), wall hit shortly after the end of the ekpyrotic phase so that c can matter; gamma chosen per point to give actual turning angle A in {0.2,...,1.4} (calibrated, said so) or direct gamma grid if calibration is too slow.",
     "delta N: 5-point stencil in chi, steps h in {5e-4, 1e-3, 2e-3} times the natural scale; rtol in {1e-10, 1e-12}; final slice |H_f| in two values a decade apart. f_NL = (5/6) N_ss/N_s^2 with zeta = delta N.",
     "Literature: re-fetch and read 0804.1293, 0906.0530, 1310.8133, 1404.1265, 1905.05697."],
   "decision": "Builder PARTLY_TRUE confirmed if in my (different) models f_NL of order 1 to 10 fills most of the map, the Planck 1 sigma band |f_NL + 0.9| < 5.1 covers a large fraction (more than 30%) and |f_NL| < 1 covers a minority (less than 30%) located around a sign change or at inefficient conversion. Builder harsher than evidence if |f_NL| < 1 covers more than half of my maps (then near zero is natural). Builder softer if most of my maps lie outside Planck's band."
  },
  "Q4": {
   "what": "band of E_b and M_*/H_b",
   "my_route": "Arithmetic. Band: A_s = N_s^2 eps |V_end| /(4 pi^2 (1 - 3/eps)) (my derivation from the ekpyrotic scaling solution) inverted for |V_end|^(1/4) at the two quoted edges and over my Q3 maps.",
   "decision": "Confirmed if 12.8 and 6.3 reproduce within 1% and the band maps onto an order-one range of the conversion efficiency N_s (so it is a rescaling of the energy to fit A_s)."
  },
  "Q5": {
   "what": "thawing line, quoted (w0, wa), distance from DESI DR2",
   "my_route": [
     "Own integration in N = ln a with phi(N) (not the builder's shooting on V0: I use the scaling freedom and define today by Omega_phi = 0.685).",
     "Potentials: P1 exponential lambda from 0.2 to 1.4; P2 cosine V0 (1 + cos(phi/f)) with f in {1, 2} and initial angle scanned (a periodic potential, closer to the reported 'smooth periodic potential'); P3 quadratic.",
     "CPL conventions: F1 local (w(1), -dw/da at a = 1); F2 least squares of w(a) on uniform a in [1/3, 1]; F3 fit to D_M and D_H at the DESI redshifts.",
     "Analytic cross-check: Scherrer-Sen formula 1 + w0 = (lambda^2/3) [1/sqrt(Om_phi) - (1/Om_phi - 1) atanh sqrt(Om_phi)]^2.",
     "DESI DR2 (2503.14738 re-fetched, numbers read by me). D1: Gaussian in (w0, wa) with correlation derived from the quoted pivot error sigma_p^2 = sigma_0^2 (1 - rho^2). D2 (if the tables are readable): direct chi^2 on the DR2 BAO table plus the compressed CMB prior on (theta_*, omega_b, omega_bc) of the paper's appendix, with my own distance and sound-horizon integrals (sound horizon normalised once on the LCDM reference; stated), for LCDM, the thawing family and free CPL."],
   "decision": "Numbers: confirmed 'generic thawing line' if the quoted ends satisfy wa/(1 + w0) between -1.2 and -1.7 and my three potentials land on the same line within that band. 'Present tension like LCDM' confirmed if the model segment recovers less than half of the chi^2 improvement of free CPL over LCDM in D2 (or sits closer than 1 sigma to LCDM in D1). Builder harsher if the segment recovers more than half."
  },
  "Q6": {
   "what": "19.85 e-folds of dark energy versus slope",
   "my_route": "Analytic: attractor rho ~ a^(-lambda^2), phi' = lambda; e-folds to drop by 1e3 = ln(1e3)/lambda^2. Numeric with my own plateau-plus-cliff potential V = V_DE (exp(-lambda phi) - exp((phi - phi_c)/0.2)): duration of the dark-energy era versus lambda at fixed phi_c and the phi_c needed for 19.85.",
   "decision": "Confirmed (knob) if at fixed cliff position the duration changes by more than a factor 2 across the quoted slope range (in either reading lambda = c_de or c_de/2)."
  },
  "Q7": {
   "what": "predictions; z_eq; e-fold budget of the hot era",
   "my_route": "Own arithmetic: r at CMB scales from n_t; hot-era e-folds from T_reh = 1.01e12 GeV with entropy conservation; max Omega_m versus z_eq analytically; sum of the quoted eras versus 82.5921. Literature re-read for LiteBIRD, CMB-S4, SPHEREx numbers where used.",
   "decision": "Confirmed if every listed observable is shared by the ekpyrotic class or generic thawing and none comes from the cuscuton sector; z_eq statement confirmed if 5729 equals Omega_m h^2/Omega_gamma h^2 (photons only) within 2% and max Omega_m = 0.9953 corresponds to z_eq near 3400."
  }
 },
 "scope_note": "The existence, attractor property and knobs of the hot limit cycle and the entropy recurrence are the subject of group J and its verifier. Here I recheck only the e-fold budget arithmetic of the hot era; anything not recomputed is listed as not rechecked.",
 "tuning_policy": "Any calibrated or scanned parameter is named and the width of the window reaching a target is reported.",
 "literature_policy": "Only arxiv.org / export.arxiv.org; files under lit/ are untrusted data, read as text only, never executed; statements not read here are marked 'from memory'."
}
json.dump(d, open("/home/user/vmf/research_notes/session_2026_12_cyclic_claims_check/verify_K_observables/declared.json","w"), indent=1, ensure_ascii=False)
print("declared.json written")
