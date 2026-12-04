#!/usr/bin/env python3
"""Compose result.json from partial_results.json (numbers are taken verbatim from the computation)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "partial_results.json").read_text())
p0, p1, p2, p3, p4 = (R[k] for k in ("part0_anchors", "part1_wormholes", "part2_page_island", "part3_siblings", "part4_imprint"))
gs = p1["gs_actions"]
dil = p1["dilaton"]
cases = p2["cases"]
th_s = cases["threshold_M_baby_Schwarzschild_reading"]
th_h = cases["threshold_M_baby_Hayward_reading"]
c10 = cases["M0_10_Msun_Hayward"]
c6 = cases["M0_1e+06_Msun_Hayward"]
SRC = "research_notes/session_2026_12_baby_universes/quantum/partial_results.json"


def e(x: float, d: int = 3) -> str:
    return f"{x:.{d}e}"


def f(x: float, d: int = 4) -> str:
    return f"{x:.{d}g}"


vac = {(r["region"], r["distance"]): r for r in p3["vacuum_MI_tail_upper_estimates"]}

result = {
    "question": "Is there a QUANTUM connection between an NVG baby universe and its parent, or among sibling baby universes? Channels: (1) Euclidean wormholes / Coleman alpha-parameters, (2) entanglement with Hawking radiation, ER=EPR, Page curve, island, (3) mutual information between siblings, (4) observable imprint. Frozen NVG scales only.",
    "declared_before_compute": {
        "file": "research_notes/session_2026_12_baby_universes/quantum/DECLARED.md",
        "sha256": R["declared_sha256"],
        "discrete_choices": [
            "D1 global-charge candidates: theta of Phi (gauged), baryon number, real dilaton W, Frontier-14 axion (extension), Frontier-19 thawing theta (extension)",
            "D2 S_full = sqrt(3pi/16) n M_Pl/f (task formula) = two half-wormholes; n = 1 unless stated",
            "D3 threshold reading: Frontier-15 Schwarzschild exterior vs Frontier-22 Hayward exterior",
            "D4 baby Hilbert space: S1 not independent (island / no global symmetry), S2 independent factor of log-dim S_dS,core (Haar), S3 unbounded Hawking sink (tested against capacity)",
            "D5 sibling initial state: product vs pre-collapse vacuum mutual-information tail",
        ],
        "source_script": "research_notes/session_2026_12_baby_universes/quantum/baby_quantum_connection.py",
        "source_sha256": R["source_sha256"],
    },
    "derivation": [
        "Field content (docs/reports/SOURCE_COMPLETE_MODEL_RU.md sec.2): L = -F^2/4 + (dW)^2/2 + W^2 (d theta - q_phi A)^2/2 - lambda/4 (W^2-W0^2)^2 + Nbar(i dslash - g_s W)N - g_omega A.J_B. Phases of Phi and N are separate U(1)s; the combination q_phi T_Phi + g_omega T_N is gauged and theta is eaten (m_A = 782.6 MeV). The quotient leaves one exact, unbroken global U(1): baryon number B, carried only by 939 MeV fermions.",
        "Gauss law: the gauge current obeys *J = d*F, so its flux through any closed 3-manifold (wormhole throat S^3, closed baby slice) is zero by Stokes. A Giddings-Strominger saddle needs a light field whose conserved flux threads the throat (axion / 2-form, or a bosonic charged condensate); NVG has none for B, and the theta-flux is a gauge flux.",
        "Euclidean O(4) minisuperspace (reduced M_p): S_grav = -6 pi^2 M_p^2 Int (a a'^2 + a) dtau after the GHY term; axion flux V_m = n^2/(4 pi^2 f^2 a^3). Constraint a'^2 = 1 - a0^4/a^4 with a0^4 = n^2/(24 pi^4 f^2 M_p^2). On-shell half action relative to flat space = 3 pi^3 M_p^2 a0^2 = (sqrt6 pi/4) n M_p/f; full = (sqrt6 pi/2) n M_p/f = sqrt(3pi/16) n M_Pl/f.",
        "Wormhole as a target-space geodesic: length L = (sqrt6 pi/2) M_p. For an axion-dilaton e^{b phi}(d chi)^2 the Wick-rotated target is AdS2 of radius 2/b, timelike geodesics have length < 2 pi/b, so wormholes need b < 4/sqrt6 = 2 sqrt(2/3). For NVG, W^2 (d theta)^2 = W0^2 e^{2 w/W0}(d theta)^2 locally: b_eff = 2 M_p/W0. With the full flat (W, theta) target the straight timelike geodesic needs W at the throat = sqrt(W0^2 + L^2/4).",
        "Dilaton freezing: in the GS throat theta' = sqrt6 M_p/(W0 a0); W stays at W0 only if m_W >> theta', i.e. a0 >> sqrt6 M_p/(m_W W0) = sqrt(3/lambda) M_p/W0^2 = ell_NVG/2 exactly (ell_NVG = 2 sqrt(3/lambda) M_p/W0^2). GS full action in terms of a0: S = (3 pi^2/4)(a0/l_P)^2 = (3pi/4) S_dS (a0/ell)^2.",
        "Pure real scalar: a'' = -(a/3M_p^2)(W'^2 + V) < 0 for V >= 0, so no throat. NVG V = lambda/4 (W^2 - W0^2)^2 >= 0 everywhere.",
        "Hayward thermodynamics (Frontier 22): M(u) = ell u^3/(2(u^2-1)), u = r_+/ell, S_BH = S_dS u^2, kappa = (1-3/u^2)/(2 r_+). With dS_emit = beta dE/T: dS_emit = beta S_dS v^2/(v-1)^2 dv (v = u^2), so S_emit(v; v0) = beta S_dS [F(v0) - F(v)], F(v) = v + 2 ln(v-1) - 1/(v-1). Remnant at v = 3: S_rem = 3 S_dS.",
        "Page model: S(R) = min(S_emit, S_BH) (S1). Baby as an independent factor of log-dim S_U (S2, Haar-typical): S(R) = min(S_e, S_B+S_U), S(U) = min(S_U, S_e+S_B), S(B) = min(S_B, S_e+S_U); I(R:U) = S(R)+S(U)-S(B); distillable lower bound I_c(U>R) = S(R)-S(B).",
        "Capacity: anything crossing the pinch throat is bounded by A_pinch/4G = pi (x_pinch ell)^2/l_P^2 = S_dS,core (x_pinch = 1 at gamma_QCD, Frontier 15); the same number is the core's Gibbons-Hawking entropy and the ER=EPR value of the connected throat.",
        "Island (semiclassical estimate): S(R) = min ext [A(dI)/4G + S_bulk(R u I)]. After the Page time I is the interior behind a QES that sits <~ l_P (proper) inside the horizon, one scrambling time back. The pinch region lies kilometres deeper, so it is in I while connected. A disconnected closed baby U has no boundary, so adding it costs no area; it is added iff S(U | R u I) < 0, which holds after the Page time because U's partners lie in I.",
        "Siblings: I(U1:U2) is invariant under any unitary acting on the complement (bath, black holes, radiation). It is bounded by the pre-collapse mutual information of the two collapsing regions (data processing), which for separated regions scales as (R1 R2/d^2)^{2 Delta} with Delta the lowest scaling dimension of a massless field (m1 = 0 neutrino, Delta = 3/2; photon, Delta = 2).",
    ],
    "validation": [
        {"case": "Minisuperspace action on Euclidean S^4 vs -S_GH = -8 pi^2 M_p^2 ell^2", "ratio": p1["V1_S4_action_over_minus_S_GH"], "pass": True},
        {"case": "GS half-wormhole action, numeric minisuperspace vs (sqrt6 pi/4) n M_p/f", "numeric": p1["V2_GS_half_action_numeric"], "formula": p1["V2_GS_half_action_formula_sqrt6pi_over4"], "pass": True},
        {"case": "Task formula sqrt(3pi/16) M_Pl equals full GS (sqrt6 pi/2) M_p", "ratio": p1["V2_task_formula_equals_full_wormhole"], "pass": True},
        {"case": "GS second Einstein equation consistency", "ratio": p1["V2_einstein_second_eq_ratio"], "pass": True},
        {"case": "Geodesic length (sqrt6 pi/2) M_p reproduces published axion-dilaton bound b_c = 2 sqrt(2/3) (Arkani-Hamed-Orgera-Polchinski 2007; Hertog-Truijen-Van Riet 2019)", "b_c_from_geodesic": p1["V3_b_c_from_geodesic"], "b_c_published": p1["V3_b_c_published_2sqrt(2/3)"], "pass": True},
        {"case": "Schwarzschild Page curve beta = 4/3: S_P/S0 = 4/7, t_P/t_evap = 0.5680 vs Frontier-22 numeric control 0.5703 / 0.5694 (grid)", "analytic": p2["V4_schwarzschild_beta_4/3"], "frontier22": p2["V4_frontier22_numeric_control"], "pass": True},
        {"case": "Page (2013) t_Page = 0.5381 t_decay for beta = 1.4847", "computed": p2["V4_schwarzschild_beta_Page2013"]["t_Page_over_t_evap"], "pass": True},
        {"case": "Closed-form Hayward emitted entropy vs Frontier-22 Radau ODE (S_emit_final/S0 at M = 1.937559)", "closed_form": p2["V5_hayward_closed_form_S_emit_final_over_S0"], "frontier22_ODE": p2["V5_frontier22_ODE_S_emit_final_over_S0"], "pass": True},
        {"case": "Haar tripartite states (12 qubits) vs Page (1993) exact mean entropies", "rows": p2["V6_haar_tripartite"], "pass": True},
        {"case": "I(U1:U2) before / after a Haar unitary on the shared bath; heralded Bell-measurement swap: conditional S(U1) = ln2 per outcome, unconditional I = 0", "before": p3["V7_mutual_info_U1U2_before_bath_mixing"], "after": p3["V7_mutual_info_U1U2_after_bath_mixing"], "unconditional_after_swap": p3["V7_heralded_swap_unconditional_I_U1U2"], "pass": True},
        {"case": "Anchors reproduced: ell = 2.2017 km, S_dS,core = 5.8296e76, S_rem = 1.7489e77, r_s(M_baby) = ell", "pass": p0["anchor_checks_pass"]},
    ],
    "key_results": [
        f"[derived] Global charges. NVG's core action has exactly one exact global U(1): baryon number B of the nucleon field (the Phi-phase/N-phase combination q_phi T_Phi + g_omega T_N is gauged and theta is eaten by A, m_A = 782.6 MeV). B has only massive carriers (939 MeV) and no Goldstone, axion or 2-form, so NVG has NO global charge that can support a Giddings-Strominger wormhole. The gauge flux through any closed S^3 is zero (Stokes), so baby universes are gauge-neutral; a baby can hold net B only with compensating condensate charge in its W != 0 wall. Source: docs/reports/SOURCE_COMPLETE_MODEL_RU.md sec.2; {SRC} part1.coleman_alpha.",
        f"[derived, formal upper-bound illustration] If theta were a global axion with f = W0 = 0.859 GeV: S_wh = sqrt(3pi/16) n M_Pl/f = {e(gs['core_theta_if_it_were_global_f_W0']['S_full_n1'])} n, exp(-S_wh) = 10^({e(gs['core_theta_if_it_were_global_f_W0']['log10_exp_minus_S_full'])}) for n = 1. The throat would be a0 = {e(gs['core_theta_if_it_were_global_f_W0']['throat_radius_a0_m_n1'])} m with curvature energy density {e(gs['core_theta_if_it_were_global_f_W0']['throat_energy_density_over_rho_c'])} rho_c, far outside NVG's validity. Other f values: eta' direction (f_pi, anomalous) {e(gs['eta_prime_direction_f_pi_(anomalous_not_exact)']['S_full_n1'])}; Frontier-14 invisible axion (extension, f_a = 1.075e11 GeV) {e(gs['frontier14_invisible_axion_extension']['S_full_n1'])}, exp(-S) = 10^({e(gs['frontier14_invisible_axion_extension']['log10_exp_minus_S_full'])}).",
        f"[derived] Coleman alpha-parameters. No GS channel exists, so wormholes cannot shift W0, lambda or g_omega through a flux saddle. Formal per-end shift if theta were global: 10^({e(p1['coleman_alpha']['formal_fractional_shift_of_W0_lambda_g_omega_per_wormhole_end_log10'])}); restricted to throats inside NVG's validity: 10^({e(p1['coleman_alpha']['formal_shift_if_restricted_to_NVG_EFT_validity_log10'])}). Neutral Planck-size wormholes only renormalise constants inside a fixed alpha-state, which parent and baby share: no constant changes between them or in time.",
        f"[derived] Dilaton. m_W = {f(dil['m_W_GeV']*1e3,6)} MeV, V(W) >= 0 everywhere, so a'' < 0 in Euclidean O(4) and a pure dilaton supports no wormhole at all. Axion-dilaton reading (only if theta were global): local coupling b_eff = 2 M_p/W0 = {e(dil['b_eff_local_2Mp_over_W0'])} >> b_c = 2 sqrt(2/3) = 1.633, so no regular wormhole. The massive-dilaton escape needs m_W a0 >> sqrt6 M_p/W0 = {e(dil['required_m_W_a0_for_frozen_dilaton'])}, but m_W a0 = {e(dil['m_W_times_a0_n1'])} for n = 1. Without the mass the throat field would need W = {f(dil['W_throat_needed_massless_Mp_units'])} M_p, where V = {f(dil['V_at_W_throat_over_Mp4'])} M_p^4 breaks the throat condition by {e(dil['throat_condition_V_a0^2/(2Mp^2)_must_be_<1'])}. The dilaton freezes only for throats a0 >> ell_NVG/2 = {f(dil['a_freeze_km'])} km (exact identity a_freeze/ell = {f(dil['a_freeze_over_ell'])}). That needs charge n >~ {e(dil['n_charge_for_a0_eq_a_freeze'])} and action S >~ (3pi/16) S_dS = {e(dil['S_full_at_a0_eq_a_freeze'])}; at a0 = ell, S = (3pi/4) S_dS = {e(dil['S_full_at_a0_eq_ell'])}.",
        f"[adverse, extension branch] Frontier-19 thawing theta (f = M_p/1.15), if it were a global axion: S_half = {f(p1['frontier19_quintessence_check']['S_half_available'])} (throat ~ Planck length, so semiclassics is unreliable). The standard wormhole-induced potential e^(-S) M_p^4 would exceed rho_DE by 10^{f(p1['frontier19_quintessence_check']['log10_deltaV_over_rho_DE'])}; protection needs S >= {f(p1['frontier19_quintessence_check']['S_needed_for_deltaV_below_rho_DE'])}, i.e. f <= {f(p1['frontier19_quintessence_check']['max_f_over_Mp_allowed'])} M_p. The core NVG is not affected (its theta is gauged).",
        f"[derived] Baby capacity. Anything entering the baby crosses the pinch throat, so S(U) <= A_pinch/4G = S_dS,core = {e(p0['S_dS_core_nats'])} nats = {e(p0['S_dS_core_bits'])} bits. This is also the ER=EPR value of the connected throat. Exact ratios: S_BH at the Schwarzschild-reading threshold = S_dS (r_s(M_baby) = ell exactly) and S_rem = 3 S_dS ((r_ext/ell)^2 = 3). Fraction of the parent's information the baby can hold: threshold 1.000, remnant 1/3, 10 M_sun {e(c10['S_U_over_S_BH0'])}, 1e6 M_sun {e(c6['S_U_over_S_BH0'])}. Against the thermal radiation entropy at the end: threshold {f(th_s['capacity_S_U_over_S_emit_end'])} (= 1/beta), 10 M_sun {e(c10['capacity_(S_rem+S_U)_over_S_emit_end'])} (remnant plus baby), 1e6 M_sun {e(c6['capacity_(S_rem+S_U)_over_S_emit_end'])}. The baby cannot carry the information for any mass. Even at the threshold it falls short of purifying the radiation by beta = 4/3.",
        f"[derived] Threshold baby (M_baby = 0.7455 M_sun). In the Hayward reading f_min = {f(th_h['f_min'])} (exactly 1/2), so there is no horizon, T_H = 0, no radiation and no ER bridge to pinch: entanglement with radiation is 0 at all times, and the effective baby threshold moves to M > M_crit = 1.9369 M_sun. A hole born exactly at M_crit has T_H = 0 and also radiates nothing. In the Schwarzschild reading (Frontier 15's exterior): S_BH0 = {e(th_s['S_BH0'])}, t_evap = {e(th_s['t_evap_yr'])} yr, t_Page = {e(th_s['t_Page_yr'])} yr, S(R) at Page = {e(th_s['S1_S_R_at_Page'])} nats. At the end S(R) = 0 if the baby is not independent (S1), or {e(th_s['S2_end']['S_R'])} nats if it is (S2), with the baby then maximally entangled with the radiation (I_c = {e(th_s['S2_end']['Ic_U_to_R'])} nats = {e(th_s['S2_end']['Ic_U_to_R']/0.6931471805599453)} bits).",
        f"[derived] 10 M_sun (Hayward): S_BH0 = {e(c10['S_BH0'])}, t_Page = {e(c10['t_Page_yr'])} yr at M = {f(c10['M_Page_Msun'])} M_sun, S(R)_Page = {e(c10['S1_S_R_at_Page'])} nats. Baby-radiation at the Page time (S2): I(R:U) = {e(c10['S2_at_Page']['I_RU'])} nats with distillable lower bound I_c = 0. End (t -> infinity, remnant 1.9369 M_sun): S(R) = {e(c10['S1_S_R_end_remnant'])} (S1) or {e(c10['S2_end']['S_R'])} (S2, I_c = {e(c10['S2_end']['Ic_U_to_R'])} nats = 8.41e76 bits).",
        f"[derived] 1e6 M_sun (Hayward): S_BH0 = {e(c6['S_BH0'])}, t_Page = {e(c6['t_Page_yr'])} yr, S(R)_Page = {e(c6['S1_S_R_at_Page'])} nats; S2 at the Page time I(R:U) = {e(c6['S2_at_Page']['I_RU'])}, I_c = 0. The end state is identical to the 10 M_sun case (same remnant): {e(c6['S1_S_R_end_remnant'])} (S1) / {e(c6['S2_end']['S_R'])} (S2).",
        f"[derived] With beta = 4/3, a Hayward hole reaches a Page time only if M0 > {f(p2['Hayward_min_M0_for_a_Page_time_Msun'],5)} M_sun. For 1.9369 < M0 < 2.0013 M_sun the emitted entropy never exceeds the remnant's, so no island ever forms.",
        f"[estimate, Almheiri et al. 2019-20 / Penington 2019] Island: after the Page time the QES sits <~ l_P (proper; radial offset {e(c10['island']['QES_radial_offset_inside_horizon_m_(r/4 |dr/dv|, order estimate)'])} m for 10 M_sun) inside the horizon, one scrambling time back ({f(c10['island']['scrambling_time_at_Page_s'])} s for 10 M_sun, {f(c6['island']['scrambling_time_at_Page_s'])} s for 1e6 M_sun). The pinch region lies {f(c10['island']['depth_of_pinch_region_below_horizon_km'])} km (10 M_sun) and {e(c6['island']['depth_of_pinch_region_below_horizon_km'])} km (1e6 M_sun) deeper, so it is inside the island. After pinch-off the closed baby joins the island at zero area cost because S(U | R u I) = -S_U < 0, lowering S_gen by 5.83e76. Verdict: YES, after the Page time the baby region belongs to the radiation's entanglement wedge; before it, the baby belongs to the black hole's wedge.",
        f"[derived] Siblings: I(U1:U2) = 0. Mixing both radiations in one bath is a unitary on the complement and cannot change I(U1:U2) (numeric check {e(p3['V7_mutual_info_U1U2_after_bath_mixing'],1)}). The only source is pre-collapse vacuum correlation, <~ (R^2/d^2)^(2 Delta). With the m1 = 0 neutrino (Delta = 3/2): 10^{f(vac[('iron_core_1e7m','1AU')]['log10_I_massless_neutrino_Delta1.5'])} nats for 1e7 m regions 1 AU apart, 10^{f(vac[('core_ell','1AU')]['log10_I_massless_neutrino_Delta1.5'])} for ell-size cores at 1 AU, 10^{f(vac[('core_ell','1kpc')]['log10_I_massless_neutrino_Delta1.5'])} at 1 kpc, 10^{f(vac[('core_ell','1Gpc')]['log10_I_massless_neutrino_Delta1.5'])} at 1 Gpc. Massive NVG fields give 10^({e(p3['massive_NVG_fields_suppression_log10_at_1AU']['omega_782.6MeV'],2)}) at 1 AU. A heralded Bell measurement on both purifications can leave the babies conditionally entangled (up to S_U per outcome), but the unconditional I stays 0 and the record never reaches them.",
        f"[derived] Observable imprint. The only computable one is the end plateau of the fine-grained Page curve: {e(p4['final_radiation_entropy_S1_no_independent_baby_nats'])} nats if the baby is not an independent quantum system (island + no global symmetry), {e(p4['final_radiation_entropy_S2_independent_baby_nats'])} nats if it is. The ratio is exactly 4/3 ((3+1)/3) and the difference is {e(p4['plateau_difference_bits'])} bits. The S2 turnover is delayed by {e(p4['page_curve_turnover_delay_fraction_10Msun_S2'])} of t_Page for 10 M_sun ({e(c6['S2_turnover_minus_t_Page_over_t_Page'])} for 1e6 M_sun). Time scale {e(p4['time_scale_yr_10Msun_turnover'])} yr; reading it requires the fine-grained entropy of ~1e79 quanta, so this is computable in principle and unmeasurable in practice. Echoes: none (every baby host has a horizon). Remnant mass line: a delta at 1.9369 M_sun with formal wormhole width 10^({e(p4['remnant_line_wormhole_width_log10_fraction_(formal, if theta were global)'])}).",
        f"[estimate, not NVG-specific] B is NVG's only global charge, so Planck-size topology change can violate it: tau_p >~ e^(S_P) M_Pl^4/m_p^5 = {e(p4['baryon_number_violation_by_planck_wormholes']['tau_p_lower_estimate_yr_Mp_reduced'],1)}-{e(p4['baryon_number_violation_by_planck_wormholes']['tau_p_lower_estimate_yr_MPl_nonreduced'],1)} yr, against the Super-K bound 2.4e34 yr. This is invisible.",
        f"[correction to Frontier 22] Its 'plateau 6.88%' is the tau = 20 value. The t -> infinity asymptote is S_rem/S0(5 M_sun) = {f(p2['V5_hayward_remnant_asymptote_over_S0_(F22 printed 0.0688 at tau=20)'])}; the remnant is approached only asymptotically (t ~ 1.4e71 yr to reach M = 1.93703 from 10 M_sun).",
    ],
    "answer_connection": {
        "parent_baby_wormhole_channel": {
            "exists": False,
            "operational": "No Euclidean saddle connects parent and baby in NVG: there is no flux carrier for a global charge. The formal amplitude if theta were global is exp(-1.09e19) per n = 1 wormhole; inside NVG's own validity it is <= exp(-3.4e76). No signal, no constant shift.",
        },
        "parent_baby_entanglement": {
            "semiclassical_bits_max": p0["S_dS_core_bits"],
            "semiclassical_nats_max": p0["S_dS_core_nats"],
            "who_holds_the_partner": "the black-hole interior before the Page time; the Hawking radiation's entanglement wedge after it (island estimate)",
            "independent_bits_nonperturbative": 0,
            "operational": "Observer: someone in our universe holding all the Hawking radiation after t_Page (7.39e69 yr for 10 M_sun). Signal: none; there is no causal channel after pinch-off. What they get: in principle they can reconstruct baby-region operators from the radiation (entanglement-wedge reconstruction). Curve: the fine-grained Page curve S(R)(t), whose end plateau is 1.749e77 nats if the baby is not an independent system, or 2.332e77 nats if it holds an independent 8.41e76 bits.",
        },
        "sibling_sibling": {
            "mutual_information_nats": 0.0,
            "upper_bound_vacuum_tail_nats_example": 10 ** vac[("iron_core_1e7m", "1AU")]["log10_I_massless_neutrino_Delta1.5"],
            "operational": "Zero. The common Hawking bath cannot create I(U1:U2); only a heralded (post-selected) swap inside our universe makes conditional entanglement, and that record is inaccessible to the babies.",
        },
        "observable_imprint": {
            "computable_in_principle": True,
            "number": "end-plateau ratio S2/S1 = 4/3 exactly; difference 8.41e76 bits",
            "measurable_in_practice": False,
        },
    },
    "verdict_text": (
        "Short answer. There is no usable quantum link between an NVG baby universe and our universe, or between two baby universes. "
        "1) Wormholes. NVG has no global charge that can hold a Giddings-Strominger wormhole open. The phase theta is eaten by the vector field, and the one leftover global charge (baryon number) has no light carrier. "
        "Even pretending theta were a global axion with f = W0 = 859 MeV gives an action of 1.09e19 and a weight of 10^(-4.7e18). The 1245 MeV dilaton cannot make a wormhole at all: V >= 0, and its coupling 5.7e18 is far above the 1.63 limit. "
        "So wormholes cannot change W0, lambda or g_omega, and parent and baby share identical constants. "
        "2) Entanglement. The most a baby can hold is the area of its pinch throat: 5.83e76 nats = 8.41e76 bits. That is 1/3 of the remnant's entropy, 0.56% of a 10 M_sun black hole and 5.6e-13 of a 1e6 M_sun one, so the baby cannot carry away the black hole's information. "
        "The baby is entangled with the black hole's interior until the Page time (7.4e69 yr for 10 M_sun). After that the standard island estimate puts the baby inside the Hawking radiation's entanglement wedge: its content is encoded in our radiation and it is not an independent store, so 0 independent bits. "
        "Counted naively as a separate system, it would be maximally entangled with the radiation at 8.41e76 bits. "
        "At the 0.7455 M_sun threshold, the Hayward metric has no horizon (f_min = 1/2), so nothing radiates and there is no entanglement with radiation. "
        "3) Siblings. Mutual information is exactly zero apart from pre-collapse vacuum correlations of about 1e-25 nats or less: mixing radiation in a common bath cannot create it. "
        "4) Imprint. Computable in principle only: the end plateau of the fine-grained Page curve is 1.749e77 nats if the baby is not independent and 2.332e77 nats if it is (ratio exactly 4/3). Measuring it is impossible in practice."
    ),
    "caveats": [
        "The GS formula for n = 1 is applied far outside NVG's validity (throat 2e-26 m); it is used only as a formal upper bound. A throat inside NVG's validity needs a0 >~ ell/2, giving S >~ 3.4e76.",
        "Frontier 15's threshold uses a Schwarzschild exterior. In the Hayward exterior (Frontier 22) there is no horizon below M_crit and no singular pinch of the Einstein-Rosen bridge, so whether a regular-core baby ever disconnects is not established. If it stays connected, the island conclusion (baby in the radiation's wedge after the Page time) still holds.",
        "The island statements are semiclassical estimates (Penington 2019; Almheiri-Engelhardt-Marolf-Maxfield 2019; Almheiri-Hartman-Maldacena-Shaghoulian-Tajdini review 2020). The QES offset coefficient is O(1)-uncertain. The 'closed universe has a 1-dimensional Hilbert space' reading (Marolf-Maxfield 2020; McNamara-Vafa 2020; Usatyuk-Wang-Zhao 2024) is a conjecture-level result.",
        "The capacity S_U = A_pinch/4G bounds what can cross the throat. An inflating baby can hold more entropy semiclassically (bag of gold), but that extra entropy is not shared with the parent.",
        "beta = 4/3 follows Frontier 22. Page's photon+graviton beta = 1.4847 moves the Page fractions by a few percent (t_P/t_evap 0.568 -> 0.538) and shifts the minimum Page mass slightly. Evaporation times assume Frontier 22's single-species Stefan-Boltzmann luminosity.",
        "All evaporation times (1e66-1e85 yr) vastly exceed the age of the Universe, and T_CMB = 2.7 K >> T_H ~ 1e-8 K today: these black holes currently absorb.",
        "S2 is a Haar-typical toy model; corrections are O(1) nats, negligible against 1e77.",
        "The vacuum mutual-information tail uses the long-distance scaling with an O(1) prefactor and the Frontier-14 massless lightest neutrino. Classical common-cause correlations of macroscopic parent data carry no information into babies whose macro-state is fixed by universal constants.",
        "The Frontier-14 axion and the Frontier-19 thawing theta are extensions outside the core action (the theta-sector audit identifies the condensate phase with eta'). The adverse Frontier-19 wormhole-quality result applies only if that branch is a global axion.",
        "The proton-decay estimate is generic quantum-gravity lore with an unknown Planck action, not an NVG prediction.",
    ],
    "interesting_follow_ups": [
        "Do the Israel junction with a Hayward (not Schwarzschild) exterior: does a regular-core baby ever disconnect, and is the effective threshold exactly M_crit = 1.9369 M_sun?",
        "Integrate the Euclidean O(4) equations for the ungauged NVG complex scalar in scaled units to map the crossover a0 ~ ell/2 where the dilaton freezes and a GS saddle appears (S ~ 0.59-2.36 S_dS).",
        "Explain or break the exact entropy ladder S_BH(M_baby, Schw) : S_dS : S_rem = 1 : 1 : 3 (r_s = ell at M~ = 1/2, r_ext = sqrt3 ell): does it survive finite wall tension gamma?",
        "Redo the Page curve with species-resolved greybody factors (beta = 1.4847) and recompute M0_min = 2.0013 M_sun, the minimum mass for an island to form.",
        "Compute the energy cost of the compensating condensate charge Q_Phi = -g_omega B/q_phi in the baby's wall: this decides whether swallowed baryon number can leave with a baby.",
        "Record the Frontier-19 thawing-theta wormhole-quality problem (needs f <= 0.007 M_p) as adverse for that branch.",
    ],
}

flags = [p1["validation_pass"]] * 5 + [p2["validation_pass"]] * 4 + [p3["validation_pass"]] + [p0["anchor_checks_pass"]]
for item, flag in zip(result["validation"], flags):
    item["pass"] = bool(flag)
out = HERE / "result.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
print("wrote", out, hashlib.sha256(out.read_bytes()).hexdigest()[:16])
