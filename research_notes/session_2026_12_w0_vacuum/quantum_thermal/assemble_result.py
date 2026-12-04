#!/usr/bin/env python3
"""Assemble result.json for direction 1 (quantum_thermal) from the partial files."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qt_core as Q  # noqa: E402

PI = math.pi
W0 = Q.W0
G_STAR = 25.25
J = lambda name: json.loads((HERE / name).read_text())
val, pa, pb, pc, pw = (J("partial_validation.json"), J("partial_part_a.json"), J("partial_part_b.json"),
                      J("partial_part_c_ms.json"), J("partial_part_c_window.json"))
decl_sha = hashlib.sha256((HERE / "declared_before_compute.json").read_bytes()).hexdigest()

qa = pa["quartic"]
q_s3 = qa["quartic_S3_drop"]
q_ms = qa["quartic_S3_ms"]
q_fv = qa["quartic_S3_FV_only"]
q_t4 = qa["quartic_T4_drop"]
m517, m250 = pa["MS"]["E517"], pa["MS"]["E250"]
lo3, lo2, aeq, aeg = (pb["variants"][k] for k in ("LO3", "LO2s", "AE_q", "AE_g"))
astro = pb["astrophysics"]
U0_tree = Q.LAM / 4 * W0 ** 4


def tD(E):
    """temperature at which the W = 0 phase has |1 + w| = 0.01 (rho_rad = 0.0075... solved exactly)"""
    # (4/3) r/(r + E) = 0.01 -> r = 0.01 E/(4/3 - 0.01)
    r = 0.01 * E / (4 / 3 - 0.01)
    return (30 * r / (PI ** 2 * G_STAR)) ** 0.25


def interp_s3(rows, T):
    pts = sorted((r["T_MeV"], r["S3_over_T"]) for r in rows if "S3_over_T" in r and r["T_MeV"] >= 1.0)
    ts, ss = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.exp(np.interp(math.log(T), ts, ss)))


E517, E250 = Q.LAM * W0 ** 4 / 8, 250.0 ** 4
TD = {"quartic": tD(pb["U_eff_0_S3ms"]), "E517": tD(E517), "E250": tD(E250)}
S3_at_TD = {"E517": interp_s3(pc["E517"]["rows"], TD["E517"]), "E250": interp_s3(pc["E250"]["rows"], TD["E250"])}
need_at_TD = {k: g_need for k, g_need in (
    ("E517", np.interp(TD["E517"], [r["T_MeV"] for r in pc["E517"]["rows"] if "S3_over_T_needed_core_tU" in r],
                       [r["S3_over_T_needed_core_tU"] for r in pc["E517"]["rows"] if "S3_over_T_needed_core_tU" in r])),
    ("E250", np.interp(TD["E250"], [r["T_MeV"] for r in pc["E250"]["rows"] if "S3_over_T_needed_core_tU" in r],
                       [r["S3_over_T_needed_core_tU"] for r in pc["E250"]["rows"] if "S3_over_T_needed_core_tU" in r])))}

# H: one-loop rho_c shifts (diagnostic only)
H = {"tree_quartic": Q.hayward_scales(U0_tree)}
for lab, rho in (("quartic_S3_drop", q_s3["U_eff_0_MeV4"]), ("quartic_S3_ms", q_ms["U_eff_0_MeV4"]),
                 ("quartic_T4_drop_diagnostic", q_t4["U_eff_0_MeV4"]),
                 ("MS_E517_tree_and_D3", E517), ("MS_E517_D3_with_scalar_loops_mu_mh", m517["D3_drop_mu_mh"]["U_eff_0_MeV4"]),
                 ("MS_E517_S3", m517["S3_drop_mu_mh"]["U_eff_0_MeV4"]),
                 ("MS_E250_tree_and_D3", E250), ("MS_E250_S3", m250["S3_drop_mu_mh"]["U_eff_0_MeV4"])):
    H[lab] = Q.hayward_scales(rho)
    H[lab]["rho_over_tree_quartic"] = rho / U0_tree
for v in H.values():
    v.pop("T_GH_MeV", None)

ms_rows = {k: {f'{r["T_MeV"]:g}': {"W0_local_min": r["W0_local_min"], "barrier_W_over_T": r.get("barrier_W_over_T"),
                                    "barrier_height_over_T4": r.get("barrier_height_over_T4"), "S3_over_T": r.get("S3_over_T"),
                                    "S3_over_T_needed_core_tU": r.get("S3_over_T_needed_core_tU"), "B4": r.get("B4"),
                                    "one_plus_w": r["one_plus_w_W0_phase"]} for r in pc[k]["rows"]} for k in ("E517", "E250")}

result = {
    "question": "Direction 1 (quantum_thermal): can one-loop quantum (Coleman-Weinberg) or thermal corrections, which follow from the action with no new parameter, turn W = 0 into a local minimum of the effective potential (stable or metastable), so that a Hayward/de Sitter core with rho_c = U_W(0) can exist? Checked for the quartic U = lambda (W^2 - W0^2)^2/4 and for the Paper-2 Migdal-Shifman dilaton U_MS (E^1/4 = 517.03 MeV matched curvature; SVZ variant 250 MeV).",
    "declared_before_compute": {
        "file": "research_notes/session_2026_12_w0_vacuum/quantum_thermal/declared_before_compute.json",
        "sha256": decl_sha, "written_utc": "2026-12-04T11:59:26Z",
        "summary": "Masses (nucleon g_s W, n = 8; vector q_phi W, n = 3; radial U''; Goldstone U'/W), schemes S3 (primary, U(1)-symmetric 1, W^2, W^4 fixed by U(W0) = 0, U'(W0) = 0, U''(W0) = tree), D3 (scale-Ward-identity 1, W^4, W^4 ln W, primary for the dilaton), T4 diagnostic; thermal c, cubic E (3 or 2 polarisations), complete one-loop + Arnold-Espinosa daisy; criteria M (B > 384.6 vacuum; S3/T > ln[T^4 V_core t_U (S3/2piT)^1.5] core), D (|1 + w| <= 0.01), H; validations V1-V5 with acceptance limits. Written before any NVG number.",
        "deviations": "V5 acceptance was reformulated after the first run: the round-3 U(0) is reproduced to machine precision only without the vector loop (the residual is exactly the vector loop at W = 0); recorded as a finding, not a failure of this computation. The O(3) bounce grid for the quartic was moved from (T0, Tc) uniformly to x = 0.5-0.998 after a thin-wall estimate showed that nucleation sits at x ~ 0.98. One analysis was added beyond the declaration: the hot metastability windows T* (run_part_c_window.py) and the D-window temperature T_D.",
    },
    "derivation": {
        "one_loop": "V1 = sum_i s_i n_i m_i^4 [ln(|m_i^2|/mu^2) - c_i]/(64 pi^2), Landau gauge, real part; nucleon n = 8, s = -1, c = 3/2, m = g_s W; vector n = 3, c = 5/6, m = q_phi W; radial m^2 = U''(W); Goldstone m^2 = U'(W)/W. Im V = n pi m^4/(64 pi^2) for tachyonic modes (Weinberg-Wu 1987).",
        "S3_curvature_identity": "For a species with mass proportional to W, the S3 conditions shift the curvature at the origin by Delta U''(0) = s n m_i(W0)^4/(16 pi^2 W0^2), independent of c_i and mu; summed: Delta U''(0) = STr M^4(W0)/(16 pi^2 W0^2) = (3 m_omega^4 - 8 M_N^4)/(16 pi^2 W0^2) = -43718 MeV^2 (checked numerically to 1e-15). The nucleon W^4 ln W term, stabilising near the origin in the CW sense, enters U''(0) through the vacuum conditions with the destabilising sign.",
        "anomaly_class_theorem": "Any U = a0 + a4 W^4 + b W^4 ln W with U'(W0) = 0, U''(W0) = m^2 > 0 is (m^2 W0^2/16)[y^4 (4 ln y - 1) + 1] + U(W0): b = m^2/(4 W0^2) > 0, so U - U(0) = b W^4 [ln(W/W0) - 1/4] < 0 near 0. In the scale-Ward-identity class a vacuum at W0 and a local minimum at W = 0 are mutually exclusive (radiative-symmetry-breaking sign, Coleman-Weinberg 1973). Nucleon and vector loops, whose masses are proportional to W, only renormalise b and are absorbed exactly by the vacuum-mass condition (U_eff = U_MS to 0.0 relative deviation).",
        "thermal": "V_T = T^4/(2 pi^2) [sum_b n_b J_B(m_b^2/T^2) - sum_f n_f J_F(m_f^2/T^2)]. High-T: coefficient of W^2/2 is c T^2 with c = sum_b n_b kappa_b/12 + sum_f n_f kappa_f/24 (m^2 = kappa W^2 + const) = lambda/3 + q_phi^2/4 + g_s^2/3; cubic -E T W^3, E = n_pol q_phi^3/(12 pi). Complete variant: CW + thermal logs combined analytically (m^4 ln m^2 cancels), Dolan-Jackiw series through y^5, Arnold-Espinosa daisy for scalars (Pi = c T^2) and the longitudinal vector (Pi_L = q_phi^2 T^2/3, or (q_phi^2 + 2 g_omega^2) T^2/3 with the nucleon Debye mass).",
        "transition": "T0: V''(0,T) = 0; Tc: degenerate minima; T1: broken minimum disappears; latent heat L = Tc d[V(Wc,T) - V(0,T)]/dT; nucleation Gamma = T^4 (S3/2 pi T)^1.5 exp(-S3/T) = H^4, H^2 = (8 pi G/3) pi^2 g* T^4/30.",
        "bounce": "O(3) and O(4) shooting with bisection on ln(phi_true - phi(0)) (kept separately to resolve thin walls down to e^-127), Bessel start near the true minimum, action direct and by the Derrick virial S = (Omega_d/d) int r^(d-1) phi'^2 dr.",
        "thresholds": f"vacuum B > ln(W0^4 t_U^4) = 384.6; hot core of radius ell held for t_U: S3/T > ln[T^4 (4 pi ell^3/3) t_U (S3/2 pi T)^1.5] = 40 (T = 1e-17 MeV) to 245 (T = 260-900 MeV).",
        "eos": "W = 0 phase at temperature T: rho = U_eff(0) + rho_rad, p = rho_rad/3 - U_eff(0), 1 + w = (4/3) rho_rad/(rho_rad + U_eff(0)), g* = 25.25.",
    },
    "validation": {
        "V1_CW_scalar_QED": {"mS2_over_mV2": val["V1_CW_scalar_QED"]["mS2_over_mV2"], "3e2/8pi2": val["V1_CW_scalar_QED"]["3e2_over_8pi2"],
                             "origin": "maximum (V''(0) = 0, V < 0 nearby); fermion-dominated control: origin a quartic minimum", "pass": val["V1_CW_scalar_QED"]["pass"]},
        "V2_EW_thermal": {"D_generic_vs_Anderson_Hall": val["V2_EW_thermal"]["c_gauge_top_over_2_vs_D_AH"][:2], "E_generic_vs_AH": val["V2_EW_thermal"]["E_generic_vs_AH"][:2],
                          "Tc_GeV": val["V2_EW_thermal"]["Tc_numeric_vs_analytic_GeV"][0], "phi_c_over_Tc": val["V2_EW_thermal"]["phi_c_over_Tc_numeric_vs_2E_over_lambda"][0],
                          "note": "textbook one-loop SM: D = 0.167, E = 0.0096, Tc = 153 GeV, phi_c/Tc = 0.149 (too weak), lattice crossover 159.5 GeV (recalled)", "pass": val["V2_EW_thermal"]["pass"]},
        "V3_thermal_functions": {"max_dev_series_vs_quad_m_over_T_le_0.5": max(max(abs(r["dev_B"]), abs(r["dev_F"])) for r in val["V3_thermal_functions"]["highT_rows"][:2]),
                                 "boltzmann_tail_ratio_m_over_T_20": [val["V3_thermal_functions"]["boltzmann_tail"][1]["ratio_B"], val["V3_thermal_functions"]["boltzmann_tail"][1]["ratio_F"]],
                                 "note": "the (l+2)! denominator of the Dolan-Jackiw series was fixed against mpmath quadrature before use", "pass": val["V3_thermal_functions"]["pass"]},
        "V4_bounce": {"O4_cubic": val["V4_bounce"]["O4_cubic"]["S"], "ref_O4": "204.8-205", "O3_cubic": val["V4_bounce"]["O3_cubic"]["S"], "ref_O3": "43.65 (= 9 x 4.85)",
                      "O3_phi2_phi4": val["V4_bounce"]["O3_quartic_phi2_2_minus_phi4_4"]["S"], "ref": "18.9 (recalled)", "pass": val["V4_bounce"]["pass"],
                      "thin_wall_check": "quartic LO3 near Tc: shooting vs thin-wall formula within 0.2 percent at x = 0.98-0.995, virial within 1e-7"},
        "V5_round3": {"T4_drop_without_vector": val["V5_round3_U0"]["T4_drop_this_without_vector_loop"], "round3_T4": 19341.80463489601,
                      "S3_drop_without_vector": val["V5_round3_U0"]["S3_drop_this_without_vector_loop"], "round3_S3": 18228.652219209667,
                      "offset_MeV_fm3": val["V5_round3_U0"]["offset_equals_vector_loop_at_W0"], "finding": val["V5_round3_U0"]["finding"], "pass": val["V5_round3_U0"]["pass"]},
        "LO_transition_vs_analytic": {"Tc": [lo3["Tc_MeV"], lo3["analytic"]["Tc"]], "Wc_over_Tc": [lo3["Wc_over_Tc"], lo3["analytic"]["Wc_over_Tc"]],
                                      "L": [lo3["latent_heat_MeV4"], lo3["analytic"]["L"]]},
        "all_pass": val["all_pass"],
    },
    "key_results": [
        f"[derived] (a) Quartic, S3 (primary): U_eff''(0) = {q_s3['U_eff_2nd_at_0_MeV2']:.4g} MeV^2 (tree -{Q.LAM * W0 ** 2:.4g}; tachyon {q_s3['tachyon_mass_at_0_MeV']:.1f} MeV vs 880.2 tree); Goldstone 'ms' {q_ms['U_eff_2nd_at_0_MeV2']:.4g}; nucleon+vector only {q_fv['U_eff_2nd_at_0_MeV2']:.4g} MeV^2. The only stationary point on (0.05 MeV, 1.5 W0] is the minimum at W0: no local minimum, no barrier near W = 0. U_eff(0) = {q_s3['U_eff_0_over_tree']:.4f} x tree (S3 drop), {q_ms['U_eff_0_over_tree']:.4f} (S3 ms). Im V(0) = {q_s3['ImV_at_0_MeV4']:.3g} MeV^4 (radial), {q_ms['ImV_at_0_MeV4']:.3g} with Goldstone.",
        f"[derived] (a) The nucleon + vector W^4 ln W^2 coefficient is B = (3 q_phi^4 - 8 g_s^4)/(64 pi^2) = {pa['B_FV_coeff_W4_lnW2']:.4f} < 0 (fermion dominated: the stabilising sign in the CW sense), but |B W^4 ln| / |U''(0) W^2/2| = 1.3e-3 at W = 0.1 W0 and 6e-3 at 0.3 W0: it cannot create a minimum or a barrier. In S3 the same loops shift U''(0) by STr M^4/(16 pi^2 W0^2) = {pa['S3_curvature_shift_FV_formula_MeV2']:.0f} MeV^2, i.e. make W = 0 more tachyonic.",
        f"[derived] (a) T4 (round-3 scheme, diagnostic): W = 0 is a corner with slope dU/dW(0+) = {q_t4['U_eff_slope_at_0plus_MeV3']:.3g} MeV^3 (odd powers of W, non-analytic in |Phi|): a maximum, U_eff(0) = {q_t4['U_eff_0_over_tree']:.4f} x tree.",
        f"[derived] (a) Paper-2 dilaton U_MS, D3 (Ward-identity scheme): nucleon + vector loops are absorbed exactly, U_eff = U_MS (deviation {m517['D3_FV_equals_tree_max_rel_dev']}); U_eff''(0) = 0 and U - U(0) = (lambda/2) W^4 [ln(W/W0) - 1/4] < 0: degenerate maximum (theorem above). Scalar loops add -0.140 W0^4 y^4 |ln y|^3 (E^1/4 = 517), which exceeds the tree term for y < 0.144 (perturbation theory fails there) and is destabilising. S3 variant: U_eff''(0) = {m517['S3_FV_only']['U_eff_2nd_at_0_MeV2']:.0f} MeV^2 (nucleon+vector), {m517['S3_drop_mu_mh']['U_eff_2nd_at_0_MeV2']:.0f} with the radial loop: quadratic maximum. SVZ E^1/4 = 250 MeV: same structure; there the nucleon loop W^4 ln W ({2 * pa['B_FV_coeff_W4_lnW2']:.4f} W0^4 y^4 ln y) is larger than the tree anomaly term ({m250['small_W_coefficients_W0^4_units']['tree_y4lny']:.4f}), so adding it without re-imposing the vacuum would destroy the minimum at W0 rather than create one at W = 0; with the vacuum imposed, S3 doubles U(0) ({m250['S3_drop_mu_mh']['U_eff_0_over_tree']:.3f} x E).",
        f"[derived] (b) Thermal mass m_W^2(T) = -lambda W0^2 + c T^2, c = lambda/3 + q_phi^2/4 + g_s^2/3 = {pb['c']:.4f} ({pb['c_parts']['scalar_lambda_over_3']:.4f} + {pb['c_parts']['vector_q2_over_4']:.4f} + {pb['c_parts']['nucleon_gs2_over_3']:.4f}); vector cubic E = q_phi^3/(4 pi) = {pb['E3_three_polarisations']:.4f} (3 pol), {pb['E2_transverse_only']:.4f} (transverse only).",
        f"[derived] (b) Quartic transition. LO (textbook, 3 pol): T0 = {lo3['T0_MeV']:.1f}, Tc = {lo3['Tc_MeV']:.1f}, T1 = {lo3['T1_MeV']:.1f} MeV, Wc/Tc = {lo3['Wc_over_Tc']:.3f} (= 2E/lambda), L = {lo3['latent_heat_MeV4']:.3g} MeV^4 = {lo3['latent_heat_over_rho_c']:.3f} rho_c = {lo3['latent_heat_over_rho_rad(Tc)']:.1e} rho_rad(Tc), barrier at Tc {lo3['barrier_at_Tc']['height_MeV4']:.3g} MeV^4 at W = {lo3['barrier_at_Tc']['W_MeV']:.1f} MeV; Tn = {lo3['T_n_MeV']:.2f} MeV, supercooling (Tc - Tn)/Tc = {lo3['supercooling_(Tc-Tn)/Tc']:.1e}. Longitudinal screened: Tc = {lo2['Tc_MeV']:.1f}, Wc/Tc = {lo2['Wc_over_Tc']:.3f}, supercooling {lo2['supercooling_(Tc-Tn)/Tc']:.1e}. Complete one-loop + daisy: Tc = {aeq['Tc_MeV']:.0f} MeV (Pi_L from Phi), {aeg['Tc_MeV']:.0f} MeV (Pi_L with the nucleon Debye mass, m_D = 8.3 T, uncontrolled), Wc/Tc = {aeq['Wc_over_Tc']:.3f}, {aeg['Wc_over_Tc']:.3f}, supercooling {aeq['supercooling_(Tc-Tn)/Tc']:.1e}, {aeg['supercooling_(Tc-Tn)/Tc']:.1e}. All variants: weak first order (perturbatively), Tc >= 0.90 GeV.",
        f"[derived] (b) Early universe: above Tc W = 0 is the stable equilibrium phase, a false vacuum only for T0 < T < Tc (window {lo3['window_(Tc-T0)/Tc']:.1e} of Tc). There U_eff(0)/rho_rad = {pb['early_universe']['LO3']['Tc_g25']['U0_over_rho_rad']:.3f} (g* = 25.25) to {pb['early_universe']['LO3']['Tc_g62']['U0_over_rho_rad']:.3f} (g* = 61.75); w = {pb['early_universe']['LO3']['Tc_g25']['w_of_W0_phase']:.3f}. Vacuum-radiation equality needs T = {pb['vacuum_radiation_equality_T_MeV']['g25']:.0f} MeV, far below the spinodal T0 = {lo3['T0_MeV']:.0f} MeV: no de Sitter era at rho_c in any variant.",
        f"[derived] (b) Astrophysics: Tc / T_SN = {astro['ratio_Tc_over_T_SN'][0]:.1f}-{astro['ratio_Tc_over_T_SN'][1]:.0f} (T_SN = 30-100 MeV). Hayward core: Gibbons-Hawking T = 1/(2 pi ell) = {astro['Hayward_core_Gibbons_Hawking_T_MeV']:.2e} MeV. A thermal core with energy density rho_c has T = {astro['thermal_core_at_rho_c_T_MeV']['g25']:.0f} MeV (g* = 25.25); reaching Tc needs rho_rad = {astro['rho_rad(Tc)/rho_c']['g25']:.1f} rho_c, above the limiting density. Degenerate matter compressed to rho_c: T = {astro['adiabatic_collapse_to_rho_c_neutron_matter']['T_for_s=1_MeV']:.0f} s MeV (neutron matter), Tc needs s = {astro['adiabatic_collapse_to_rho_c_neutron_matter']['s_per_baryon_needed_for_Tc']:.1f}-{astro['adiabatic_collapse_to_rho_c_symmetric_matter']['s_per_baryon_needed_for_Tc']:.1f} per baryon (collapse cores have s ~ 1-2), and finite mu_B raises W (Paper 2 Stueckelberg line), away from W = 0.",
        f"[derived] (b) U_MS thermal, favourable variant (nucleon + vector thermal loops, scalar loops omitted): because U_MS''(0) = 0, W = 0 is a local minimum at every T > 0 (curvature = c_FV T^2, c_FV = {pc['c_FV']:.4f}). Barrier at W_b = {pc['E517']['rows'][7]['barrier_W_over_T']:.2f} T, height {pc['E517']['rows'][7]['barrier_height_over_T4']:.4f} T^4 at T = 50 MeV (E^1/4 = 517); global Tc = {pc['E517']['Tc_global_MeV']:.0f} MeV (517), {pc['E250']['Tc_global_MeV']:.0f} MeV (250). Complete variant (scalar loops): curvature T^2 [c_FV + (kappa/12)(4 ln y + 1)] -> -infinity as W -> 0, so W = 0 is a maximum at every T; a shallow thermal minimum can sit at W ~ W* e^-1/2 (W* = {pc['E517']['complete_variant_small_W']['W_star_MeV']:.0f} MeV for 517, {pc['E250']['complete_variant_small_W']['W_star_MeV']:.1e} MeV for 250).",
        f"[derived] (c) Zero T: no barrier in any scheme or potential, so no bounce; the W = 0 state rolls classically (quartic: e-folding time hbar/{q_s3['tachyon_mass_at_0_MeV']:.0f} MeV = {Q.HBAR_MEV_S / q_s3['tachyon_mass_at_0_MeV']:.2e} s; U_MS in D3: degenerate hilltop, ~1.5 e-folds in the core's de Sitter expansion as found in the baby-universe refutation).",
        f"[derived] (c) Thermal bounces, U_MS favourable variant: S3/T = {pc['E517']['rows'][0]['S3_over_T']:.2f} (T = T_GH = 1e-17 MeV), {pc['E517']['rows'][7]['S3_over_T']:.2f} (50 MeV), {pc['E517']['rows'][8]['S3_over_T']:.2f} (100 MeV) for E^1/4 = 517 against 40-220 needed for a core held for t_U; SVZ 250: {pc['E250']['rows'][0]['S3_over_T']:.2f}, {pc['E250']['rows'][7]['S3_over_T']:.1f}, {pc['E250']['rows'][8]['S3_over_T']:.1f}. O(4) B = {pc['E517']['rows'][0]['B4']:.2f}-{pc['E517']['rows'][8]['B4']:.1f} (517) vs 384.6 (vacuum).",
        f"[derived] (c) Hot metastability windows (S3/T above the core threshold): quartic T* = {pw['quartic']['LO3']['T_star_MeV']:.2f} MeV to Tc = {lo3['Tc_MeV']:.2f} MeV (width {pw['quartic']['LO3']['window_fraction_(Tc-T*)/Tc']:.1e} Tc); U_MS 517: T* = {pw['E517']['T_star_MeV']:.0f}-{pw['E517']['Tc_global_MeV']:.0f} MeV; U_MS 250: T* = {pw['E250']['T_star_MeV']:.0f}-{pw['E250']['Tc_global_MeV']:.0f} MeV. In every window 1 + w = {pw['quartic']['LO3']['one_plus_w_at_T_star']:.2f} (quartic), {pw['E517']['one_plus_w_at_T_star']:.2f} (517), {pw['E250']['one_plus_w_at_T_star']:.2f} (250): the core is a hot plasma, not de Sitter.",
        f"[derived] (D vs M) The de Sitter condition |1 + w| <= 0.01 needs T <= T_D = {TD['quartic']:.0f} MeV (quartic, where W = 0 is a maximum: T0 = {lo3['T0_MeV']:.0f} MeV), {TD['E517']:.0f} MeV (U_MS 517: S3/T = {S3_at_TD['E517']:.1f} vs {need_at_TD['E517']:.0f} needed) and {TD['E250']:.0f} MeV (U_MS 250: S3/T = {S3_at_TD['E250']:.1f} vs {need_at_TD['E250']:.0f}). The M window and the D window never overlap.",
        "[derived] Minimal new parameter in this direction (S3 logic): a boson with mass proportional to W and n m_X(W0)^4 >= 8.9e13 MeV^4 (m_X >= 3.07 GeV for n = 1, 2.33 GeV for n = 3) would flip U''(0) of the quartic; for U_MS (S3 only) n m_X^4 >= 5.1e12 MeV^4 (1.50 GeV, n = 1). In the D3 class no loop content can do it (theorem). Each is a new particle and coupling, not a correction from the action.",
    ],
    "verdict": "does_not_stabilize",
    "verdict_text": (
        "Quantum and thermal corrections that follow from the action do not make W = 0 a usable false vacuum. "
        f"At zero temperature W = 0 stays a maximum in every scheme: for the quartic the one-loop curvature is {q_s3['U_eff_2nd_at_0_MeV2']:.3g} MeV^2 (tachyon {q_s3['tachyon_mass_at_0_MeV']:.0f} MeV), and the nucleon-dominated W^4 ln W term, which has the stabilising CW sign, is 1e-3 of the W^2 term at W = 0.1 W0. "
        "For the Paper-2 dilaton the Ward-identity scheme absorbs the nucleon and vector loops exactly, and a theorem forbids a minimum at W = 0 for any potential a0 + a4 W^4 + b W^4 ln W with its vacuum at W0; the S3 scheme gives a quadratic maximum and scalar loops make it worse. "
        f"Heat restores W = 0 only above Tc = {lo3['Tc_MeV']:.0f} MeV (quartic, leading order; {aeq['Tc_MeV'] / 1e3:.2f}-{aeg['Tc_MeV'] / 1e3:.1f} GeV with daisy terms) through a weak first-order transition (Wc/Tc = {min(v['Wc_over_Tc'] for v in (lo3, lo2, aeq, aeg)):.2f}-{max(v['Wc_over_Tc'] for v in (lo3, lo2, aeq, aeg)):.2f}, supercooling <= {max(v['supercooling_(Tc-Tn)/Tc'] for v in (lo3, lo2, aeq, aeg)):.1e}; 3D lattice universality for this type-II Abelian Higgs sector points to a continuous transition). "
        f"The W = 0 phase there is radiation dominated (U(0)/rho_rad = {pb['early_universe']['LO3']['Tc_g25']['U0_over_rho_rad']:.3f}, w = {pb['early_universe']['LO3']['Tc_g25']['w_of_W0_phase']:.2f}), so there is no de Sitter era. No astrophysical core reaches Tc: supernova cores are {lo3['Tc_MeV'] / 100:.0f}-{lo3['Tc_MeV'] / 30:.0f} times colder at leading order (up to {astro['ratio_Tc_over_T_SN'][1]:.0f} with the daisy variants), a thermal core at rho_c has T = {astro['thermal_core_at_rho_c_T_MeV']['g25']:.0f} MeV, and the Hayward core's Gibbons-Hawking temperature is 1.4e-17 MeV. "
        f"The most favourable case is the dilaton with its scalar loops omitted: thermal nucleon and vector masses make W = 0 a local minimum at any T > 0, but for T <= 100 MeV S3/T = {min(r['S3_over_T'] for r in pc['E517']['rows'][:9]):.2f}-{max(r['S3_over_T'] for r in pc['E517']['rows'][:9]):.1f} (E^1/4 = 517 MeV) and {min(r['S3_over_T'] for r in pc['E250']['rows'][:9]):.1f}-{max(r['S3_over_T'] for r in pc['E250']['rows'][:9]):.0f} (SVZ 250 MeV) against {min(r['S3_over_T_needed_core_tU'] for r in pc['E517']['rows'][:9]):.0f}-{max(r['S3_over_T_needed_core_tU'] for r in pc['E250']['rows'][:9]):.0f} needed for a core lasting t_U. "
        f"Long life occurs only in narrow hot windows just below Tc, where 1 + w = {min(pw['quartic']['LO3']['one_plus_w_at_T_star'], pw['E517']['one_plus_w_at_T_star'], pw['E250']['one_plus_w_at_T_star']):.2f}-{max(pw['quartic']['LO3']['one_plus_w_at_T_star'], pw['E517']['one_plus_w_at_T_star'], pw['E250']['one_plus_w_at_T_star']):.2f}; where |1 + w| <= 0.01 (T <= {TD['E250']:.0f}-{TD['E517']:.0f} MeV) the W = 0 state decays at once. The windows where M holds and where D holds do not overlap in any variant. "
        f"Criteria: M fails, D fails, H unchanged (ell = 2.2017 km, M_crit = 1.9369 M_sun, M_baby = 0.7455 M_sun stay the author's numbers; one-loop U(0) shifts are {100 * (min(q_s3['U_eff_0_over_tree'], q_ms['U_eff_0_over_tree'], q_t4['U_eff_0_over_tree']) - 1):+.1f} to {100 * (max(q_s3['U_eff_0_over_tree'], q_ms['U_eff_0_over_tree'], q_t4['U_eff_0_over_tree']) - 1):+.1f} percent for the quartic and do not rescue the core). No new parameter was introduced."
    ),
    "criteria": {
        "M": {"pass": False,
              "zero_T": "no local minimum at W = 0 for the quartic (S3, T4) or U_MS (D3, S3), any Goldstone treatment or mu; no barrier, B = 0 (classical roll)",
              "finite_T": "local minimum only for T0 < T (quartic, T0 >= 900 MeV) or any T > 0 (U_MS favourable variant only); S3/T exceeds the core threshold only in hot windows just below Tc",
              "numbers": {"quartic_T_star_to_Tc_MeV": [pw["quartic"]["LO3"]["T_star_MeV"], lo3["Tc_MeV"]],
                          "MS517_T_star_to_Tc_MeV": [pw["E517"]["T_star_MeV"], pw["E517"]["Tc_global_MeV"]],
                          "MS250_T_star_to_Tc_MeV": [pw["E250"]["T_star_MeV"], pw["E250"]["Tc_global_MeV"]]}},
        "D": {"pass": False, "T_D_MeV_for_|1+w|<=0.01": TD,
              "S3_over_T_at_T_D": S3_at_TD, "needed_at_T_D": need_at_TD,
              "metric_obtained": "in the windows where W = 0 lives long the core is a hot plasma with w = 0.0-0.33 plus a small vacuum term: a radiation-dominated (Tolman-type) fluid ball, not a de Sitter core; it has no regular static Hayward interior"},
        "H": {"pass": "not applicable (M and D fail); numbers unchanged",
              "one_loop_rho_c_diagnostic": H},
    },
    "new_parameters": {"count": 0, "list": [],
                       "discrete_choices": ["renormalisation scheme S3 / D3 / T4", "Goldstone drop / ms", "mu (S3 and D3 with nucleon+vector loops are mu independent; D3 with scalar loops varied x0.5-x2)",
                                            "vector cubic 3 or 2 polarisations; Debye mass from Phi only or with nucleons", "g* = 25.25 or 61.75", "U_MS normalisation E^1/4 = 517.03 or 250 MeV", "U_MS thermal: with or without scalar loops"],
                       "minimal_parameter_that_would_be_needed": pa["minimal_parameter"]},
    "consequences_for_cores": [
        "A static Hayward core at rho_c = U_W(0) gets no support from one-loop or thermal effects: at the core's own temperature (Gibbons-Hawking 1.4e-17 MeV, or any T below 100 MeV) W = 0 is a maximum (quartic) or decays in a few inverse temperatures (dilaton, favourable variant).",
        f"A W = 0 core that is long-lived must be a hot plasma at T within a few percent of Tc ({pw['E250']['T_star_MeV']:.0f}-{lo3['Tc_MeV']:.0f} MeV depending on the potential) with w = 0-0.33; its energy density is 1-40 rho_c and its metric is a radiation fluid ball, not Hayward.",
        "Collapsing stars (T = 30-100 MeV, s ~ 1-2) and the matter inside NVG black holes (finite mu_B raises W) do not reach Tc; the Frontier-15 baby threshold and the Hayward M_crit remain conditional on an unexplained core.",
        "The early-universe W = 0 phase above Tc is real (symmetric phase), but it is radiation dominated and exits through a weak or continuous transition with supercooling < 5e-4: no inflationary or de Sitter episode at rho_c.",
    ],
    "caveats": [
        "Perturbation theory is poor here: lambda = 1.05, g_omega^2/4pi = 8.15 (nucleon Debye mass 8.3 T), and the scalar daisy term, (lambda/pi) sqrt(c) T^2 = 0.33 T^2, is a third of the leading thermal mass c T^2. Tc ranges from 0.90 to 3.1 GeV across variants; every variant gives Tc >= 0.9 GeV, which is all the conclusions use.",
        "Order of the transition: the one-loop cubic gives a weak first-order transition. The scalar-to-vector mass ratio squared is 2.53 (type II), and 3D U(1)+Higgs lattice studies (Kajantie et al. 1998, Mo-Hove-Sudbo 2002, recalled from memory) find a continuous transition deep in type II. Either way, latent heat and supercooling are small or zero.",
        "At T ~ 1 GeV real QCD is deconfined; the hadronic action is used outside its domain. The statement is about the action as written, which is what the brief asks.",
        "U_MS near W = 0: the effective quartic coupling runs like ln W, scalar loops grow like ln^3 W and dominate the tree for y < 0.14 (E^1/4 = 517). One-loop results there need RG improvement; the sign found (destabilising) agrees with the boson-dominated CW logic.",
        "Tachyonic modes: the real part of the one-loop potential is used, Im V(0) = 3.0e9 MeV^4 (radial), 6.0e9 with the Goldstone, the standard Weinberg-Wu decay of the homogeneous state.",
        "The favourable U_MS variant drops the scalar loops by choice; it is reported only to bound the best case, and it still fails M and D jointly.",
        "Round-3 cross-check: its CW U(0) omitted the vector loop at W = 0 (-3 m_omega^4/(128 pi^2) = -115.9 MeV/fm^3, 0.6 percent). This does not affect round-3 conclusions that use y >= 0.02 but should be noted when quoting its U0.",
        "Finite mu_B was not computed here (another direction); the statement that density raises W is taken from Paper 2.",
        "Core threshold uses V_core = (4 pi/3) ell^3 and t_U = 13.8 Gyr; any core lifetime between 1 s and 1e60 yr shifts the threshold by less than about 100 and does not change any conclusion (the misses are by factors 10-1000 in S3/T).",
    ],
    "files": {
        "declaration": "research_notes/session_2026_12_w0_vacuum/quantum_thermal/declared_before_compute.json",
        "core_module": "research_notes/session_2026_12_w0_vacuum/quantum_thermal/qt_core.py",
        "scripts": ["run_validation.py", "run_part_a.py", "run_part_b.py", "run_part_c_ms.py", "run_part_c_window.py", "assemble_result.py"],
        "partials": ["partial_validation.json", "partial_part_a.json", "partial_part_b.json", "partial_part_c_ms.json", "partial_part_c_window.json"],
        "logs": ["log_part_b.txt", "log_part_c_ms.txt", "log_part_c_window.txt"],
        "run": "cd /home/user/vmf && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=verification .venv-research/bin/python -B research_notes/session_2026_12_w0_vacuum/quantum_thermal/<script>",
    },
    "U_MS_thermal_rows": ms_rows,
}
(HERE / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float))
print(json.dumps({"TD": TD, "S3_at_TD": S3_at_TD, "need_at_TD": need_at_TD}, indent=1, default=float))
for k in result["key_results"]:
    print("-", k)
print(result["verdict_text"])
print(json.dumps(H, indent=1))
