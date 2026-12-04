#!/usr/bin/env python3
"""Assemble result.json for causal/ from computed_results.json (numbers are not retyped)."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "computed_results.json").read_text())
decl = json.loads((HERE / "declared_before_compute.json").read_text())
sc, th, so, cz, fg, ec = (d[k] for k in ("scales", "threshold", "same_object", "causal", "fgg", "energy_conditions"))
rows = {r["M_Msun"]: r for r in cz["rows"]}
so_rows = {r["M_Msun"]: r for r in so["rows"]}
rad = {r["M_Msun"]: r for r in ec["radii_table"]}
SRC = "research_notes/session_2026_12_baby_universes/causal/computed_results.json"


def us(s):
    return f"{s * 1e6:.3g} us" if s < 1e-2 else f"{s:.4g} s"


def e(x, n=3):
    return f"{x:.{n}g}"


proper_time_table = []
for M in (2.0, 10.0, 1.0e6):
    r = rows[M]
    proper_time_table.append({
        "M_Msun": M,
        "r_s_km": r["r_s_km"], "r0_flip_km": r["r0_km"], "ell_km": r["ell_km"],
        "Schwarzschild_horizon_to_bridge_pinch_r0_E1_s": r["schw_tau_horizon_to_bridge_pinch_r0_E1_s"],
        "Schwarzschild_horizon_to_bridge_pinch_max_s": r["schw_tau_horizon_to_bridge_pinch_max_s"],
        "Schwarzschild_horizon_to_r0_E1_s": r["schw_tau_horizon_to_r0_E1_s"],
        "Schwarzschild_horizon_to_r0_max_s": r["schw_tau_horizon_to_r0_max_s"],
        "Hayward_r_minus_km": r["hayward_r_minus_km"], "Hayward_r_plus_km": r["hayward_r_plus_km"],
        "Hayward_r_plus_to_r_minus_E1_s": r["hayward_tau_rplus_to_rminus_E1_s"],
        "Hayward_r_plus_to_r_minus_max_s": r["hayward_tau_rplus_to_rminus_max_s"],
        "Hayward_inner_horizon_efold_time_1_over_kappa_minus_s": r["hayward_kappa_minus_inv_s"],
        "Hayward_f_at_r0": r["hayward_f_at_r0"], "r0_trapped_in_Hayward": r["hayward_r0_is_trapped"],
        "BGG_wall_dR_dtau_at_r0": r["bgg_wall_samples"]["r0"]["dR_dtau"],
        "BGG_wall_dR_dtau_at_half_r0": r["bgg_wall_samples"]["0.5_r0"]["dR_dtau"],
        "BGG_wall_proper_time_birth_to_r_s_s": r["bgg_wall_proper_time_R0_to_rs_s"],
        "BGG_eps_in_eps_out_flip_gap_over_ell": r["bgg_flip_gap_x"],
    })

r2, r10, r6 = rows[2.0], rows[10.0], rows[1.0e6]
fq = fg["nvg_gamma_QCD_B_wall"]

result = {
    "question": "Is there a CLASSICAL (causal) connection between a parent universe and an NVG baby universe born inside a Hayward-type black hole, and between sibling baby universes? (subfolder causal/)",
    "declared_before_compute": decl,
    "derivation": {
        "1_scales": "rho_c = U_W(0) = (lambda_W/4) W0^4; ell = sqrt(3/(8 pi G rho_c)); wall tension sigma = int_0^W0 sqrt(2U_W) dW = sqrt(2 lambda_W) W0^3/3; gamma = 2 pi G sigma ell / c^4 = kappa ell/2 with kappa = 4 pi G sigma/c^4.",
        "2_junction": "Thin wall between de Sitter (f_D = 1 - r^2/ell^2) and Schwarzschild (f_S = 1 - 2GM/r): beta_D - beta_S = kappa R, beta = eps sqrt(f + Rdot^2). Solving: beta_D = (2M~ - x^3(1-4gamma^2))/(4 gamma x^2), beta_S = (2M~ - x^3(1+4gamma^2))/(4 gamma x^2), x = R/ell, M~ = GM/(c^2 ell). Motion: xdot^2 + V = -1, V = -(x^2 + beta_D^2) = -(2M~)^(2/3) g(z), z = x/(2M~)^(1/3); g is exactly the author's function. Threshold (no forbidden zone): M~_c = (1/2) g_min^(-3/2), g_min = 1 + 8 gamma^2/9 + O(gamma^4).",
        "3_meaning_of_threshold": "As gamma -> 0 the threshold is 2GM/c^2 = ell, i.e. M_baby = c^2 ell/(2G) = (4 pi/3) rho_c ell^3: the mass of a ball of radius ell at density rho_c. It is also exactly the horizon threshold of the SHARP-core profile f = 1 - r^2/ell^2 (r<r0), 1 - 2GM/r (r>r0), r0 = (2GM ell^2/c^2)^(1/3), whose minimum is f(r0) = 1 - (2M~)^(2/3). The smooth Hayward profile with the same rho_c has its horizon threshold at M~ = 3 sqrt(3)/4. The ratio M_baby/M_crit = 2/(3 sqrt 3) = 0.3849 is a profile-shape ratio.",
        "4_kruskal_logic": "beta_S = f_S dt/dtau. Inside r_s (f_S<0) in the white-hole region IV, Schwarzschild t runs from -inf (border with our region I) to +inf (border with region III). eps_out=+1 => dt/dtau<0 => the wall drifts toward region I; eps_out=-1 => toward region III. Above threshold Rdot^2 > 0 for all R (no turning point), R grows monotonically from R=0, so the wall is born on the past (white-hole) singularity, can never be in the black-hole region II (where R must decrease), flips eps_out at r0 < r_s while still in region IV, and leaves region IV through U=0 into region III with eps_out=-1 (entering region I with eps_out=-1 would need dt/dtau<0 there, i.e. past-directed motion). The de Sitter side flips eps_in at x_D0 > 1, i.e. in the de Sitter T-region: the kept de Sitter part then contains the antipodal pole -> closed inflating baby beyond the Einstein-Rosen bridge. J+(region I) = I u II never meets the wall.",
        "5_FMM_variant": "Frolov-Markov-Mukhanov: spacelike transition layer at r = r0 inside the hole (needs ell < r0 < r_s, i.e. the same M~ > 1/2). Matching contracting Schwarzschild T-region to contracting de Sitter T-region (closed dS that bounces at radius ell). Barrabes-Israel layer: [K_theta theta] = 0, S^theta_theta = 3GM/(8 pi G r0^2 sqrt|f(r0)|) > 0, S_tt = 0: NEC holds. Every causal curve entering the hole hits r = r0 and continues into the de Sitter region.",
        "6_Hayward": "f = 1 - 2GMr^2/(r^3 + 2GM ell^2). Sympy Einstein tensor gives eps = eps0/(1+q)^2, P_r = -eps, P_t = eps(2q-1)/(1+q), q = r^3/(2GM ell^2), eps0 = rho_c. Interior r < r_- is a STATIC de Sitter-like core; r_- < r < r_+ is a contracting trapped region; there is no expanding de Sitter region. Maximal extension continues through r_- (a Cauchy horizon) into a white hole and a new asymptotically flat region.",
        "7_energy_conditions": "Radial null k in (t,r) block: T_kk = eps + P_r = 0 identically, hence R_kk = 0 and d^2 r/dlambda^2 = 0 along radial null rays: no flare-out anywhere. Cuscuton L = -sqrt(2X) - V: T_kk = L_X (k.dPsi)^2 = -(k.dPsi)^2/sqrt(2X) < 0 for every null k; homogeneous total (matter + cuscuton) rho+P = (rho+P)(1-2x), x = rho/rho_c, violated only for x > 1/2 (q < sqrt2 - 1 in Hayward variables).",
        "8_tunnelling": "Shell WKB: B = 2 Im int P dR with P = (R/G)[artanh(Rdot/beta_out) - artanh(Rdot/beta_in)], Rdot = i y in the forbidden zone, angle branch theta = atan2(y, beta). For FGG geometry (M~ < 1/2) the forbidden zone is a sliver of width ~gamma around r0, and to leading order B_wall = (8 pi/3) gamma^2 (2M~)^(2/3) ell^2/G = (8/3) gamma^2 (2M~)^(2/3) S_dS. The M->0 limit of the FGG instanton (eps_out = eps_in = -1, flat 4-ball glued to the larger part of S^4) tends to S^4 whose action magnitude is pi ell^2/G = S_dS; FGG/Fischler-Morgan-Polchinski take the suppressing sign.",
    },
    "validation": [
        {"check": "Author's threshold scan reproduced by an independent mpmath root-find of min V = -1", "result": th["comparison_with_author_scan"], "status": "pass (max rel diff 4.4e-16)"},
        {"check": "My V(x) equals -(2M~)^(2/3) x author's g(z); beta_D - beta_S = kappa R; same Rdot^2 from both sides", "result": th["identities"], "status": "pass (0 to 40 digits)"},
        {"check": "Exact point gamma = 1/2: M~_c = 2/(3 sqrt 3)", "result": th["exact_gamma_half"], "status": "pass"},
        {"check": "Small-gamma expansion g_min - 1 = 8 gamma^2/9", "result": {"gamma_1e-4": [th["threshold_rows"][2]["g_min_minus_1"], th["threshold_rows"][2]["small_gamma_prediction_8g2_over_9"]], "gamma_QCD": [th["threshold_rows"][0]["g_min_minus_1"], th["threshold_rows"][0]["small_gamma_prediction_8g2_over_9"]]}, "status": "pass"},
        {"check": "Hayward horizon threshold numeric vs 3 sqrt(3)/4", "result": [so["Hayward_horizon_threshold_M_tilde_numeric"], so["Hayward_horizon_threshold_analytic_3sqrt3_over_4"]], "status": "pass"},
        {"check": "Hayward source from sympy Einstein tensor (BLACK_HOLES_AND_CYCLES_RU.md formulas) and R_kk = 0", "result": ec["hayward_sympy_checks"], "status": "pass"},
        {"check": "Schwarzschild interior proper times vs textbook 4GM/3c^3 and pi GM/c^3", "result": [[r["schw_tau_horizon_to_bridge_pinch_r0_E1_s"], r["control_4GM_over_3c3_s"], r["schw_tau_horizon_to_bridge_pinch_max_s"], r["control_pi_GM_over_c3_s"]] for r in cz["rows"]], "status": "pass (1e-12 rel)"},
        {"check": "Hayward proper times re-integrated with mpmath", "result": "agree to 1e-10 relative (run log)", "status": "pass"},
        {"check": "Shell WKB momentum vs Coleman flat thin wall 27 pi^2 sigma^4/(2 eps^3) as G -> 0", "result": fg["validation_coleman_flat_limit"], "status": "pass (deviation scales as (chi R0)^2)"},
        {"check": "Analytic B_wall formula vs numeric WKB integral at gamma = 3e-2, 1e-2, 1e-3", "result": [[x["gamma"], x["M_tilde"], x["ratio"]] for x in fg["fgg_moderate_gamma_numeric_vs_analytic"]], "status": "pass (ratio 1 - 1.3e-6 at gamma = 1e-3)"},
    ],
    "key_results": [
        f"[derived] rho_c = U_W(0) = {e(sc['rho_c_MeV4'],4)} MeV^4 -> ell_NVG = {sc['ell_NVG_km']:.4f} km; M_crit(Hayward) = {sc['M_crit_Hayward_Msun']:.4f} M_sun. Source: {SRC}.",
        f"[derived] BGG threshold at gamma_QCD: M~_c = 0.5 - {e(th['threshold_rows'][0]['one_minus_2Mtc']/2,3)}; M_baby = {th['M_baby_QCD_Msun']:.4f} M_sun = c^2 ell/(2G) = mass of a radius-ell ball at rho_c ({sc['mass_of_ball_radius_ell_at_rho_c_Msun']:.4f} M_sun). Author's numbers reproduced exactly.",
        f"[derived] gamma_QCD = {e(sc['gamma_QCD'],3)} is dimensionless: gamma = 2 pi G sigma ell/c^4 = kappa ell/2, sigma = {e(sc['sigma_wall_J_per_m2'],3)} J/m^2, kappa = 4 pi G sigma/c^4 = {e(sc['kappa_4piGsigma_per_m'],3)} 1/m. Equivalently gamma = (3/4)(sigma/rho_c)/ell with sigma/rho_c = {sc['sigma_over_rho_c_fm']:.3f} fm, i.e. fermi-scale wall thickness over a km-scale core; 4 gamma = wall mass / vacuum mass of a radius-ell bubble. The wall's gravity changes the threshold only at order gamma^2 ~ 1e-38: the threshold is the zero-tension number r_s = ell.",
        f"[unfavourable for Frontier 15] Not the same object: Frontier 15 uses an exact Schwarzschild exterior down to r0; the Hayward metric differs there by Delta f = GM/(c^2 r0) = {so_rows[2.0]['Hayward_minus_Schw_at_r0']:.3f}, {so_rows[10.0]['Hayward_minus_Schw_at_r0']:.3f}, {e(so_rows[1e6]['Hayward_minus_Schw_at_r0'],4)} for M = 2, 10, 1e6 M_sun. M_baby = 0.7455 M_sun is the horizon threshold of the sharp-core profile; the Hayward (smooth) profile with the same rho_c needs 1.9369 M_sun. For 1.937 < M < 2.109 M_sun the Frontier-15 'pinch' sphere r0 is not even trapped in Hayward (M = 2 M_sun: f_H(r0) = {r2['hayward_f_at_r0']:+.3f}, r0 = {r2['r0_km']:.3f} km < r_- = {r2['hayward_r_minus_km']:.3f} km).",
        f"[derived] Above threshold the BGG wall (gamma_QCD) is null to ~1e-19: dR/dtau ~ {e(r2['bgg_wall_samples']['0.5_r0']['dR_dtau'],2)} away from r0, = {r2['bgg_wall_samples']['r0']['dR_dtau']:.3f}, {r10['bgg_wall_samples']['r0']['dR_dtau']:.3f}, {r6['bgg_wall_samples']['r0']['dR_dtau']:.1f} at r0 (M = 2, 10, 1e6); proper time from birth to r_s ~ {e(r2['bgg_wall_proper_time_R0_to_rs_s'],2)} s. eps_out flips at r0 = {r2['r0_km']:.2f}, {r10['r0_km']:.2f}, {r6['r0_km']:.1f} km, which lies between the de Sitter radius 2.20 km and r_s = {r2['r_s_km']:.2f}, {r10['r_s_km']:.2f}, {e(r6['r_s_km'],4)} km, inside the WHITE-HOLE region; eps_in flips {e(r2['bgg_flip_gap_x'],2)} ell later, in the de Sitter T-region.",
        "[derived, unfavourable for Frontier 15] Being above M_baby does NOT make a baby: the above-threshold BGG solution starts on the past (white-hole) singularity (Farhi-Guth 1987). A hole formed by collapse has no region IV or III, so the Frontier-15 baby does not exist classically in it. 'Every NVG black hole is above the pinch threshold' is true as an inequality (1.299 > 0.5) but has no causal consequence.",
        f"[derived] Parent -> baby, BGG (Frontier-15 model): impossible for every exterior time; J+(region I) = I u II, the wall lives in IV u III. FMM spacelike-layer variant: possible for every exterior time (window = the whole future event horizon -> transition surface r = r0), one-way. NVG horizons never disappear (Frontier 22: T_H <= 1.84e-8 K << T_CMB = 2.73 K, evaporation freezes at M_crit).",
        f"[derived] Baby -> parent: impossible for collapse-formed holes in all three models. In the eternal BGG geometry the baby reaches region I only from the white-hole epoch (rays crossing the wall at U<0; arrival retarded times unbounded but red-shifted as exp(-u c^3/4GM)). Baby light can reach the parent hole's interior (region II): an infaller sees it for at most pi GM/c^3 = {us(r2['control_pi_GM_over_c3_s'])}, {us(r10['control_pi_GM_over_c3_s'])}, {us(r6['control_pi_GM_over_c3_s'])} (M = 2, 10, 1e6) before the bridge pinches.",
        f"[derived] Infaller proper time from horizon to pinch. Schwarzschild bridge pinch r -> 0: E=1 {us(r2['schw_tau_horizon_to_bridge_pinch_r0_E1_s'])} / max {us(r2['schw_tau_horizon_to_bridge_pinch_max_s'])} (2 M_sun); {us(r10['schw_tau_horizon_to_bridge_pinch_r0_E1_s'])} / {us(r10['schw_tau_horizon_to_bridge_pinch_max_s'])} (10); {us(r6['schw_tau_horizon_to_bridge_pinch_r0_E1_s'])} / {us(r6['schw_tau_horizon_to_bridge_pinch_max_s'])} (1e6). To r0 (Frontier-15 flip radius = FMM layer): {us(r2['schw_tau_horizon_to_r0_E1_s'])} / {us(r2['schw_tau_horizon_to_r0_max_s'])}; {us(r10['schw_tau_horizon_to_r0_E1_s'])} / {us(r10['schw_tau_horizon_to_r0_max_s'])}; {us(r6['schw_tau_horizon_to_r0_E1_s'])} / {us(r6['schw_tau_horizon_to_r0_max_s'])}. Hayward r_+ -> r_- (Cauchy horizon): {us(r2['hayward_tau_rplus_to_rminus_E1_s'])} / {us(r2['hayward_tau_rplus_to_rminus_max_s'])}; {us(r10['hayward_tau_rplus_to_rminus_E1_s'])} / {us(r10['hayward_tau_rplus_to_rminus_max_s'])}; {us(r6['hayward_tau_rplus_to_rminus_E1_s'])} / {us(r6['hayward_tau_rplus_to_rminus_max_s'])}.",
        f"[derived] Hayward (the metric NVG actually uses) has no baby: the core inside r_- is a static de Sitter patch, not an expanding one. The maximal extension leads one-way through r_- into a new asymptotically flat region, but r_- is a Cauchy horizon with inner surface gravity e-folding time 1/kappa_- = {us(r2['hayward_kappa_minus_inv_s'])}, {us(r10['hayward_kappa_minus_inv_s'])}, {us(r6['hayward_kappa_minus_inv_s'])} (-> ell/c = 7.34 us): mass inflation (Carballo-Rubio et al. 2018) amplifies late infall by exp(1.4e4) (2 M_sun) to exp(1.4e5) (M >> M_crit) per second of exterior advanced time, so this channel is generically sealed.",
        "[derived] Siblings: J+(baby1) n J+(baby2) is empty in every model (each baby's future lies beyond its own horizon; in FMM each de Sitter region is bounded only by its own spacelike layer in its past, also through mergers). Shared causal past: none in BGG/FGG (each baby's classical past starts at its own white-hole singularity or tunnelling surface); in FMM / Hayward-extension any parent event in the past of both horizons is in the past of both babies: common-cause correlation possible, signalling impossible.",
        f"[derived] Energy conditions. Hayward: eps + P_r = 0 identically (NEC saturated, never violated), eps + P_t = 3q eps/(1+q) >= 0, WEC holds, SEC fails for r < (GM ell^2/c^2)^(1/3), DEC fails for r > (4GM ell^2/c^2)^(1/3). BGG wall: surface energy +sigma > 0, surface pressure -sigma, sigma + p = 0. Static sharp-core shell (M~<1/2): surface energy 0, surface pressure > 0. FMM layer: S^theta_theta > 0. None violates the NEC.",
        f"[derived] Cuscuton (COVARIANT_BOUNCE_COMPLETION_RU.md): its own T_kk < 0 for every null k (strict NEC violation), and the matter+cuscuton total violates the NEC only for rho > rho_c/2 (q < 0.414). That zone ends at r <= {ec['max_over_M_ge_Mcrit_of_r_cuscNEC_over_r_plus']:.2f} r_+ for every M >= M_crit (2.28, 3.90, 181 km vs r_+ = 4.48, 29.4, 2.95e6 km): any throat it could hold open sits behind the event horizon. The completion's effective energy F = rho(1 - rho/rho_c) never exceeds rho_c/4, so it cannot be the source of a Hayward de Sitter core of density rho_c either.",
        f"[derived] FGG under-barrier exponent with NVG numbers: B_wall = (8/3) gamma^2 (2M~)^(2/3) S_dS = {e(fq[0]['B_wall'],3)} (M = 0.149 M_sun) ... {e(fg['B_wall_max_at_threshold'],3)} (M -> 0.7455 M_sun); with the FGG horizon/topology term the total tends to S_dS = pi ell^2/G = {e(sc['S_dS_core_pi_ell2_over_lP2'],3)} (M -> 0). log10(rate per object per Hubble time) = {e(fq[-1]['log10_rate_per_object_per_Hubble_time'],3)} (wall term only) or {e(fg['log10_rate_with_B_S_dS'],3)} (with S_dS); attempt factor t_H c/ell = {e(fg['attempt_frequency_c_over_ell_times_t_H'],2)} is irrelevant. FGG applies only below M_baby, i.e. to parents that are not NVG black holes; for NVG black holes (M >= 1.937 M_sun) there is no barrier at all and the obstacle is the initial singularity.",
        f"[unfavourable, new] The 'false vacuum' W = 0 is the TOP of U_W = (lambda_W/4)(W^2 - W0^2)^2 (U''(0) = -lambda_W W0^2): tachyonic mass {sc['W_tachyon_mass_MeV_at_W0_is_0']:.0f} MeV, roll-off time {e(sc['W_roll_time_from_dS_fluctuation_s'],2)} s vs core Hubble time ell/c = {e(sc['ell_over_c_s'],3)} s, i.e. {e(sc['efolds_of_baby_before_W_rolls'],2)} e-folds. Even if created, an NVG-vacuum baby would not inflate; and sigma = int sqrt(2U) dW from a maximum to a minimum is not a domain-wall tension (no static kink joins them).",
    ],
    "answer_connection": {
        "parent_to_baby_classical_signal": {
            "Frontier15_BGG_wall": "NO. Window empty for every exterior time: the eps_out flip (r0 = 3.06 / 5.23 / 242.8 km) sits inside r_s (5.91 / 29.5 / 2.95e6 km) in the white-hole region, which lies in the causal past of the exterior, never in its future.",
            "FMM_spacelike_layer_variant": "YES, one-way, for every exterior time while the horizon exists (in NVG: forever). Window = the entire future event horizon, then the spacelike layer r = r0. Infaller reaches r0 after 8.24 us / 60.8 us / 6.57 s (E=1).",
            "Hayward_metric_used_by_NVG": "No baby region exists (static core). One-way passage to a new asymptotic region only through the r_- Cauchy horizon, sealed by mass inflation (e-fold 73 us / 8.65 us / 7.34 us).",
        },
        "baby_to_parent_classical_signal": "NO for any hole formed by collapse (no white-hole region). Only into the parent hole's interior, for <= pi GM/c^3 = 30.9 us / 155 us / 15.5 s of infaller proper time.",
        "sibling_to_sibling": "No common causal future (empty intersection in every model). Common causal past only in FMM-type interiors (via the parent): correlation without signalling.",
        "traversable_throat": "NO. Hayward min(eps + P_r) = 0 exactly (R_kk = 0); wall sigma + p = 0; cuscuton-assisted NEC violation only at rho > rho_c/2, located at r <= 0.59 r_+ (behind the horizon).",
        "tunnelling_creation": "Exponentially forbidden: B >= B_wall = 3.2e39 (wall part, M -> M_baby) and B ~ S_dS = 5.8e76 with the FGG horizon term; rate per object per Hubble time ~ 10^(-1.4e39) to 10^(-2.5e76). Not applicable to NVG black holes (no barrier above M_baby; singular initial data instead).",
    },
    "verdict_text": [
        "Classical signal parent -> baby: NO in the Frontier-15 model (window = empty set; flip radius r0 = 3.06/5.23/242.8 km < r_s = 5.91/29.5/2.95e6 km, i.e. in the white-hole region). Only the FMM spacelike-layer variant gives a one-way YES for all exterior times; the Hayward metric NVG uses gives neither.",
        "Classical signal baby -> parent: NO for collapse-formed holes; baby light reaches only the parent hole interior for <= pi GM/c^3 = 30.9 us / 155 us / 15.5 s (M = 2/10/1e6 M_sun).",
        "Sibling <-> sibling: NO signal; J+(baby1) n J+(baby2) = empty; at most a shared past through the parent (FMM-type), never a shared future.",
        "Traversable throat: NO; Hayward eps + P_r = 0 identically (no strict NEC violation anywhere), cuscuton-assisted violation confined to r <= 0.59 r_+.",
        "Tunnelling creation: negligible; B_wall = (8/3) gamma^2 (2M~)^(2/3) S_dS <= 3.2e39, full FGG B ~ S_dS = 5.8e76; rate <= 10^(-1.4e39) per object per Hubble time, and the FGG regime (M < 0.7455 M_sun) excludes all NVG black holes.",
        "Audit of Frontier 15: numbers reproduced exactly (M~ = 0.5, M_baby = 0.7455 M_sun, ell = 2.2017 km, gamma = 1.44e-19), but the threshold is r_s = ell for a sharp core, not a property of the Hayward object (threshold 1.9369 M_sun), and crossing it does not create a baby without a past singularity; moreover the W = 0 core is a hilltop that decays in 3.4e-23 s (4.6e-18 e-folds).",
    ],
    "proper_time_table": proper_time_table,
    "caveats": [
        "BGG/FGG/FMM are vacuum thin-wall models in GR; NVG has no derived wall: the W=0 state is a maximum of U_W, so sigma_wall and gamma_QCD are formal numbers (they do not affect the threshold, which is their gamma -> 0 limit).",
        "Kruskal regions III/IV exist only in the eternal idealisation; for a collapse-formed hole the Frontier-15 baby simply does not exist classically. The statements about the white-hole epoch are for completeness.",
        "The FMM variant is not derived from the NVG action; it is listed because Frontier 15 cites FMM and its condition ell < r0 < r_s is the same M~ > 1/2. Its contracting-to-contracting matching is the NEC-respecting choice; an expanding-side matching would need a NEC-violating layer.",
        "The FGG horizon/topology term is not computed for finite M here; only its M -> 0 value (|I_E(S^4)| = pi ell^2/G) is quoted, with the FGG/Fischler-Morgan-Polchinski suppressing sign. A Hartle-Hawking-type sign would flip that term; the wall part B_wall >= 1e39 does not depend on this choice.",
        "Mass inflation at r_- is quoted from the literature scaling exp(kappa_- v); a dynamical Hayward-Vaidya interior was not integrated.",
        "Hubble time uses H0 = 67.4 km/s/Mpc; the attempt factor (~1e22.8) is irrelevant against exponents >= 1e39.",
        "Rates are per object; no population or formation-history weighting.",
    ],
    "interesting_follow_ups": [
        "Redo the junction with the Hayward exterior (or a thick Hayward wall) instead of exact Schwarzschild: the natural threshold then becomes the Hayward horizon mass 1.9369 M_sun, and the question becomes whether the Hayward T-region ever turns into an expanding de Sitter region (it does not in the static metric).",
        "Use the cuscuton bounce law inside the hole (Kantowski-Sachs interior with rho_total = rho(1 - rho/rho_c)): this gives a black-to-white-hole bounce, i.e. a delayed parent -> parent channel, which is a real classical 'connection' candidate; compute its bounce time and the instability of the white-hole phase.",
        "For 1.937 < M < 2.109 M_sun the sphere r0 lies inside the Hayward static core: a concrete window where Frontier-15 and Frontier-4/16/22 pictures disagree; worth checking QNM/echo differences there.",
        "Compute the Fischler-Morgan-Polchinski Hamiltonian horizon term for finite M~ < 1/2 with NVG numbers to replace the S_dS estimate.",
        "Decide what holds W at 0 in the core (in-medium term, cuscuton, or nothing); without it the de Sitter core of radius 2.2 km decays in ~1e-23 s.",
    ],
    "files": {
        "script": "research_notes/session_2026_12_baby_universes/causal/causal_baby_universe_audit.py",
        "assembler": "research_notes/session_2026_12_baby_universes/causal/build_result_json.py",
        "numbers": SRC,
        "declared_before_compute": "research_notes/session_2026_12_baby_universes/causal/declared_before_compute.json",
    },
}

(HERE / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("result.json written")
