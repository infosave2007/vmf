#!/usr/bin/env python3
"""Assemble inventory/result.json from c1_c2_results.json, c3_results.json, c4_results.json and the author's stored records.
Every number below is read from those files or is simple arithmetic shown inline; literature values quoted from memory are flagged."""
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = Path("/home/user/vmf")
c1 = json.loads((H / "c1_c2_results.json").read_text())
c3 = json.loads((H / "c3_results.json").read_text())
c4 = json.loads((H / "c4_results.json").read_text())
gate = json.loads((R / "verification/nvg_unified_primary_gate_pairing_results.json").read_text())
f5 = json.loads((R / "verification/nvg_frontier5_hades_spectral_dileptons_results.json").read_text())
f3 = json.loads((R / "verification/nvg_frontier3_hyperons_fullgr_fmodes_results.json").read_text())
f16 = json.loads((R / "verification/nvg_frontier16_kerr_hayward_ergoregion_stability_results.json").read_text())
f4 = json.loads((R / "verification/nvg_frontier4_hayward_qnm_shadow_lisa_results.json").read_text())

row = c1["summary_row"]
lk = c1["heldout_eval"]["likelihood"]["primary_rotation"]
st = c1["heldout_eval"]["likelihood"]["secondary_static"]
blind = c1["blind"]
skins = gate["stage_b1_blind_six_nuclei_winner"]["summary_metrics"]
ca48_z = (skins["Delta_R_np_Ca48_fm"] - 0.121) / 0.026          # CREX 0.121 +- 0.026 (exp+model, quoted from memory)
pb_z = (skins["Delta_R_np_Pb208_fm"] - 0.283) / 0.071           # PREX-II 0.283 +- 0.071 (quoted from memory)
mrex_z = (skins["Delta_R_np_Pb208_fm"] - 0.283) / 0.03          # if MREX (+-0.03 fm) kept the PREX-II centre
pole = [p for p in f5["hades_and_fair_in_medium_poles"] if p["condition"] == "HADES_1_0n0"][0]

# soft comparator for J0737A: Lattimer-Schutz I at R = 11.0 km (radius preferred by J0614 at 1.44 Msun); arithmetic only
M, Rk = 1.338185, 11.0
I_soft = 0.237 * M * 1.98841e33 * (Rk * 1e5) ** 2 * (1 + 4.2 * M / Rk + 90 * (M / Rk) ** 4) / 1e45
I = {k: v["J0737A"]["I_1e45_gcm2"] for k, v in blind.items()}
sig10 = 0.10 * I["NVG-Bridge8"]

inventory = [
 {"rank": 1, "id": "bridge8_joint_heldout_verdict", "tier": "A: existing held-out data",
  "computed": "the author's frozen NVG-Bridge8 beta-equilibrium EOS (the EOS behind every nuclear/astro frontier of Cycles 8-10 and Papers 2-3) "
              "through the session's pre-registered 8-term likelihood + 16O 1p + ground state + vacuum",
  "inputs": "Bridge8 frozen parameters (verification/nvg_unified_primary_gate_pairing_results.json winner); "
            "verification/nvg_heldout_joint_likelihood_audit.py evaluate_table; SLy crust; Hartle-Thorne rotation",
  "new_parameters": 0,
  "observable": "R_eq(1.44) of J0614, R(1.418) of J0437, R(1.34), R(2.07), M_max, Lambda_tilde, S_2(0.10), E_PNM/N(0.10), 16O 1p splitting",
  "measurement": "NICER (J0614 Mauviard+2025, J0437 Choudhury+2024, J0030, J0740), GW170817, Brown 2013, 16O 1p 6.18 MeV",
  "effect_vs_error": f"chi2 = {row['chi2']:.2f} (nu 8), p = {row['p_chi2_nu']:.4f}; z_PIT(J0614) = {row['z_PIT_J0614']:.2f}; z(S_2(0.10)) = +{lk['z_PIT']['S2']:.2f} "
                     f"(pred {lk['predictions']['S2']:.2f} vs 25.5 +- 1.0 MeV); 16O 1p = {row['split_16O_1p_LDA']:.2f} MeV (passes)",
  "feasibility": "21 s wall for Bridge8 + validation + 6-model blind table (computed)",
  "status": "COMPUTED (C1)"},
 {"rank": 2, "id": "bridge8_neutron_skins_CREX_PREX", "tier": "A: existing held-out data",
  "computed": "48Ca and 208Pb neutron skins of Bridge8 (author's spherical Dirac-Hartree, stored record; no recompute needed)",
  "inputs": "verification/nvg_unified_primary_gate_pairing_results.json stage_b1_blind_six_nuclei_winner", "new_parameters": 0,
  "observable": "Delta r_np(48Ca), Delta r_np(208Pb)",
  "measurement": "CREX 0.121 +- 0.026 fm, PREX-II 0.283 +- 0.071 fm (JLab 2021-22, quoted from memory); MREX (Mainz MESA/P2, +-0.03 fm, ~2030+)",
  "effect_vs_error": f"48Ca: {skins['Delta_R_np_Ca48_fm']:.3f} fm, z = +{ca48_z:.2f}; 208Pb: {skins['Delta_R_np_Pb208_fm']:.3f} fm, z = {pb_z:.2f}; "
                     f"at MREX precision with the PREX-II centre z = {mrex_z:.1f}",
  "feasibility": "0 min (stored); a re-run of the author's Dirac-Hartree is minutes", "status": "READ FROM RECORD"},
 {"rank": 3, "id": "ti50_pu244_livermorium", "tier": "A: existing held-out data",
  "computed": "Frontier-20/21 fusion-evaporation model, unchanged, applied to 244Pu(50Ti,4n)290Lv",
  "inputs": "verification/nvg_frontier20_z120_synthesis_cross_sections.py _reaction_excitation_curve, P_CN,ref from 48Ca+249Cf", "new_parameters": 0,
  "observable": "sigma(50Ti + 244Pu -> 290Lv + 4n)",
  "measurement": "LBNL 88-inch, Gates et al. 2024 PRL 133 172502: 0.44 +0.58/-0.28 pb (quoted from memory, 2 events)",
  "effect_vs_error": f"model peak {c3['pred_4n_peak_pb']:.3f} pb (E* = 40 MeV), {c3['pred_4n_at_Estar42_pb']:.3f} pb at E* = 42; ratio {c3['ratio_pred_peak_over_meas']:.2f}; "
                     f"log-z = +{c3['z_log_peak']:.2f}; verdict {c3['verdict']}",
  "feasibility": "16 s (computed)", "status": "COMPUTED (C3)"},
 {"rank": 4, "id": "in_medium_omega_mass", "tier": "A: existing held-out data (comparability caveat)",
  "computed": "omega pole mass at n0 in Bridge8 (Frontier 5 record): transverse and longitudinal",
  "inputs": "verification/nvg_frontier5_hades_spectral_dileptons_results.json", "new_parameters": 0,
  "observable": "in-medium omega mass shift at n0",
  "measurement": "CBELSA/TAPS omega photoproduction on nuclei (line shape, transparency, excitation function: real potential ~ -(15..40) MeV with ~30 MeV errors; from memory); HADES pi-A / Ag+Ag dileptons (running 2024-2028)",
  "effect_vs_error": f"m_omega_T = {pole['m_omega_T_MeV']:.1f} MeV (+{100*(pole['m_omega_T_MeV']/782.6-1):.1f} %), m_omega_L = {pole['m_omega_L_MeV']:.1f} MeV "
                     f"(+{100*(pole['m_omega_L_MeV']/782.6-1):.1f} %): repulsive +20/+60 MeV vs data consistent with 0 to attractive; ~0.6-1.7 sigma; "
                     "mean-field only (no nucleon-loop polarisation)",
  "feasibility": "0 min (stored); a width/polarisation calculation is hours", "status": "READ FROM RECORD"},
 {"rank": 5, "id": "STAR_net_proton_kurtosis", "tier": "A: existing held-out data (comparability caveat)",
  "computed": "chi4/chi2 along freeze-out (Paper 3 record)", "inputs": "verification/nvg_unified_hic_bns_thermal_results.json", "new_parameters": 0,
  "observable": "kappa sigma^2 of net-baryon (proxy net-proton) vs sqrt(s_NN)",
  "measurement": "STAR BES-I/BES-II and 3 GeV fixed target (kappa sigma^2 at 3 GeV ~ -0.85 +- 0.09 stat +- 0.82 sys, from memory)",
  "effect_vs_error": "Paper 3: +0.087 at 3 GeV -> ~1.1 sigma; monotone fall 0.90 -> 0.28 (7.7 GeV) vs the non-monotonic BES pattern; grand-canonical baryon "
                     "susceptibilities are not net-proton cumulants (acceptance, volume fluctuations, baryon conservation)",
  "feasibility": "0 min (stored); acceptance/conservation corrections are hours", "status": "READ FROM RECORD"},
 {"rank": 6, "id": "pseudocritical_curvature_kappa2", "tier": "A: existing held-out data",
  "computed": "curvature kappa2 of T_pc(mu_B) of the Polyakov-NVG model (Frontier 13) at small mu_B",
  "inputs": "verification/nvg_frontier13_polyakov_lattice_crossover.py", "new_parameters": 0,
  "observable": "kappa2 = -T_pc d T_pc/d mu_B^2", "measurement": "HotQCD 2019 kappa2 = 0.012(4); WB 2020 0.0153(18) (from memory)",
  "effect_vs_error": "CEP at (145, 600) with T_pc(0) = 170 implies an average kappa ~ 0.009 over mu/T <= 4 (arithmetic, not a small-mu value); "
                     "small-mu kappa2 not computed; error 0.002-0.004",
  "feasibility": "minutes (one T_pc root-find per mu_B)", "status": "NOT COMPUTED"},
 {"rank": 7, "id": "J0737A_moment_of_inertia", "tier": "B: scheduled measurement",
  "computed": "I of pulsar A (1.338185 Msun) by Hartle slow rotation for Bridge8 and five comparators",
  "inputs": "c1_c2_results.json blind.*.J0737A (same EOS/crust pipeline)", "new_parameters": 0,
  "observable": "I_A (1e45 g cm^2)",
  "measurement": "double-pulsar Lense-Thirring periastron advance; ~10 % (68 %) expected with MeerKAT + SKA1-mid around 2030 (Hu et al. 2020, from memory); "
                 "present: only an upper bound (Kramer et al. 2021, ~3e45, from memory)",
  "effect_vs_error": f"Bridge8 {I['NVG-Bridge8']:.3f}, TW99 {I['TW99']:.3f}, DD-ME2 {I['DD-ME2']:.3f}, FSUGold {I['FSUGold']:.3f}, NL3 {I['NL3']:.3f}, "
                     f"NVG island {I['NVG_island_y0.84']:.3f}; J0614-like R = 11 km (Lattimer-Schutz arithmetic) {I_soft:.2f}. "
                     f"At 10 %: Bridge8 vs TW99 {(I['NVG-Bridge8']-I['TW99'])/sig10:.1f} sigma, Bridge8 vs R = 11 km {(I['NVG-Bridge8']-I_soft)/sig10:.1f} sigma",
  "feasibility": "seconds per EOS (computed)", "status": "COMPUTED (C2)"},
 {"rank": 8, "id": "blind_R1p0_R1p8_Lambda", "tier": "B: scheduled measurement",
  "computed": "R(1.0), R(1.8), Lambda(1.4), Lambda(1.8), equal-mass Lambda_tilde(1.36) for Bridge8 and comparators",
  "inputs": "c1_c2_results.json blind", "new_parameters": 0,
  "observable": "radii of light/heavy pulsars; tidal deformability of the next BNS",
  "measurement": "NICER further sources, eXTP (~2030), O5 BNS (late 2020s), ET/CE (2035+; sigma(Lambda_1.4) ~ 10-30)",
  "effect_vs_error": (f"Bridge8 R(1.0) {blind['NVG-Bridge8']['R_of_M']['1.0']:.2f}, R(1.8) {blind['NVG-Bridge8']['R_of_M']['1.8']:.2f} km, "
                      f"Lambda1.4 {blind['NVG-Bridge8']['Lambda_of_M']['1.4']:.0f}, Lambda1.8 {blind['NVG-Bridge8']['Lambda_of_M']['1.8']:.0f}; "
                      f"TW99 R(1.8) {blind['TW99']['R_of_M']['1.8']:.2f}, Lambda1.4 {blind['TW99']['Lambda_of_M']['1.4']:.0f}. "
                      "Radius difference 0.8 km vs eXTP ~0.5 km -> ~1.6 sigma; ET Lambda error ~20 -> >5 sigma between models"),
  "feasibility": "seconds (computed)", "status": "COMPUTED (C2)"},
 {"rank": 9, "id": "Z120_50Ti_249Cf", "tier": "B: running experiment",
  "computed": "sigma(50Ti + 249Cf -> 299(120)*, 4n) = 138.5 fb (Frontier 20/21); rescaled by the Lv miss of C3",
  "inputs": "c3_results.json", "new_parameters": 0, "observable": "Z = 120 production cross section",
  "measurement": "LBNL 88-inch (50Ti beam, running since 2024-25), earlier GSI-TASCA upper limit ~200 fb (from memory)",
  "effect_vs_error": f"138.5 fb (65 fb if the factor-{c3['ratio_pred_peak_over_meas']:.1f} Lv overestimate carries over); 1 event per ~3-7 days at 6 pmicroA; "
                     "a null over ~1 month of beam would cut the prediction by a factor ~3-5",
  "feasibility": "computed (C3)", "status": "COMPUTED (C3)"},
 {"rank": 10, "id": "postmerger_f_peak", "tier": "B/C: ET, CE (2035+)",
  "computed": "f_peak from Bauswein-type relations (Frontier 3/18 records)", "inputs": "f3 bauswein_post_merger_f_peak_kHz; Frontier 18", "new_parameters": 0,
  "observable": "dominant post-merger frequency for 1.35+1.35",
  "measurement": "Einstein Telescope / Cosmic Explorer, few events per year at SNR > 5",
  "effect_vs_error": f"{f3['part_b_full_gr_fmodes']['bauswein_post_merger_f_peak_kHz']:.3f} kHz (F3) / 2.478 kHz (F18); relation scatter ~0.1 kHz; TW99-like R1.6 smaller by ~0.7 km gives ~+0.25 kHz -> ~2 sigma",
  "feasibility": "minutes (relation on the C2 radii)", "status": "READ FROM RECORD"},
 {"rank": 11, "id": "kerr_hayward_BNS_remnants", "tier": "C: far future",
  "computed": "Kerr-Hayward horizon threshold M_crit(a) vs remnant (M, chi) of GW190425, GW170817, GW230529",
  "inputs": "c4_results.json (Frontier 7 kerr_hayward_delta unchanged)", "new_parameters": 0,
  "observable": "horizon or not for the collapse product of a BNS; ergoregion-instability GW (Frontier 16: 2.6 Msun, a 0.7: f_GW 1.45 kHz, tau 1.5e5 s)",
  "measurement": "ET/CE long-duration post-merger searches",
  "effect_vs_error": "GW170817 collapse product horizonless over the whole (M 2.4-2.65, chi 0.6-0.8) box; GW190425 horizonless if chi > 0.68-0.71; "
                     "order-of-magnitude strain for 0.1 Msun c^2 radiated over 1.5e5 s at 1.45 kHz from 40 Mpc: h ~ 4e-26 vs O2-era CW sensitivity ~4e-25 (arithmetic, not code)",
  "feasibility": "seconds (computed)", "status": "COMPUTED (C4)"},
 {"rank": 12, "id": "K_sym", "tier": "C: indirect only", "computed": "K_sym of Bridge8", "inputs": "c1_c2_results.json nuclear", "new_parameters": 0,
  "observable": "curvature of the symmetry energy", "measurement": "only indirect (NS + nuclear inference, sigma ~ 100 MeV)",
  "effect_vs_error": f"K_sym = {c1['nuclear']['K_sym']:.1f} MeV (J {c1['nuclear']['J']:.1f}, L {c1['nuclear']['L']:.1f}); effect/error < 0.5", "feasibility": "seconds (computed)",
  "status": "COMPUTED (C1)"},
 {"rank": 13, "id": "haloscope_12p80GHz", "tier": "B/C", "computed": "theta-axion mass 52.95 micro-eV (Frontier 14, c_nu = 1)", "inputs": "Frontier 14 record",
  "new_parameters": "1 discrete choice (c_nu = 1); photon coupling not fixed", "observable": "haloscope line at 12.80 GHz",
  "measurement": "high-frequency haloscopes (ORGAN, CAPP, MADMAX later)", "effect_vs_error": "undefined: g_a-gamma-gamma not predicted, so no sensitivity comparison possible",
  "feasibility": "n/a", "status": "NOT COMPUTABLE AS STATED"},
 {"rank": 14, "id": "sum_neutrino_masses", "tier": "B", "computed": "Sum m_nu = 58.68 meV (Frontier 14)", "inputs": "record", "new_parameters": 0,
  "observable": "Sum m_nu", "measurement": "DESI + CMB-S4 / Simons Obs. (sigma ~ 15-20 meV, ~2030)",
  "effect_vs_error": "identical to the generic normal-ordering m1 = 0 value (~58.7-59 meV): no discriminating power vs other m1 = 0 models",
  "feasibility": "n/a", "status": "READ FROM RECORD"},
 {"rank": 15, "id": "hayward_ringdown_LVK", "tier": "C: effect << error", "computed": "QNM shift of a horizonful Hayward BH (Frontier 4)",
  "inputs": "f4 hayward_horizon_shadow_qnm_scan", "new_parameters": 0, "observable": "f_220 shift for 60 Msun remnant",
  "measurement": "LVK O4/O5 ringdown (1-3 %)", "effect_vs_error": "l/M ~ 0.025 -> |df/f| ~ 5e-5 (scaling of the stored l=0.1 row) -> effect/error ~ 1e-3: null",
  "feasibility": "n/a", "status": "NULL"},
 {"rank": 16, "id": "baby_universe_BH_mass_function", "tier": "C: no channel", "computed": "imprint of M_baby / M_crit on the BH mass function",
  "inputs": "Frontier 15 + c4", "new_parameters": 0, "observable": "feature in dN/dM",
  "measurement": "LVK population (GWTC-4)", "effect_vs_error": "every horizonful NVG BH is already above M_baby (0.75 < 1.94 Msun); the only mass scale is M_crit(a), "
                     "which is not fixed by any datum (0.99-11.7 Msun across the author's potential variants, C4); no population signature at > 5 Msun: null. "
                     "The connection question itself is left to causal/ and quantum/",
  "feasibility": "n/a", "status": "NULL"},
 {"rank": 17, "id": "th229_theta_DM", "tier": "C: effect << error", "computed": "Frontier 23", "inputs": "record", "new_parameters": "vacuum-drift branch needs zeta_W,DE (new)",
  "observable": "delta omega/omega of the 229Th clock", "measurement": "229Th nuclear clocks (2024+)",
  "effect_vs_error": "3.7e-36 vs 1e-21: 14 orders below; the drift branch needs a new mixing parameter", "feasibility": "n/a", "status": "NULL"},
 {"rank": 18, "id": "BMV_entanglement", "tier": "C (2030s)", "computed": "Frontier 24", "inputs": "record", "new_parameters": 0,
  "observable": "gravitationally induced entanglement", "measurement": "BMV-type tabletop experiments (2030s)",
  "effect_vs_error": "the NVG phase equals the Newtonian phase of any quantum-mediated gravity: does not discriminate NVG from linearised quantum GR",
  "feasibility": "n/a", "status": "NOT DISCRIMINATING"},
 {"rank": 19, "id": "magnetar_QPO", "tier": "A (existing) but not falsifiable as stated", "computed": "Frontier 26 crust modes 25/446 Hz",
  "inputs": "record", "new_parameters": "two discrete crust variants (paste x0.5, entrainment)", "observable": "QPO frequencies",
  "measurement": "SGR 1806-20, SGR 1900+14 (RXTE)", "effect_vs_error": "variant band 17.7-30 Hz / 315-536 Hz covers the observed set; no single number to test",
  "feasibility": "n/a", "status": "READ FROM RECORD"},
 {"rank": 20, "id": "cas_a_cooling", "tier": "not held-out", "computed": "Frontier 11", "inputs": "record",
  "new_parameters": "neutron 3P2 gap T_c,max = 4.02e8 K chosen", "observable": "Cas A decline 3.78 %/10 yr",
  "measurement": "Chandra ACIS (later analyses give ~1.5-3 %/10 yr, from memory)", "effect_vs_error": "gap tuned, so agreement is not a test", "feasibility": "n/a",
  "status": "NOT HELD-OUT"},
]

conflicts = [
 {"id": "K1", "severity": "high",
  "author_claim": "Cycles 8-10 and Papers 2-3 use the frozen NVG-Bridge8 EOS as validated (zero refit; R1.4 = 12.958 km in Frontier 26, Lambda_tilde 657 in Frontier 18)",
  "author_source": "docs/unified/NVG_CYCLE8_*, NVG_CYCLE9_* (F17, F18), NVG_CYCLE10_* (F25, F26), NVG_PAPER2_*, NVG_PAPER3_*",
  "session_result": f"the session's pre-registered joint verdict rejects Bridge8 on S: chi2 {row['chi2']:.2f}, p {row['p_chi2_nu']:.4f} (static radii: chi2 {st['chi2']:.2f}, p {st['p_chi2_nu']:.4f}); "
                    f"z_PIT(J0614) {row['z_PIT_J0614']:.2f}; S_2(0.10) = {lk['predictions']['S2']:.2f} MeV vs 25.5 +- 1.0 (z {lk['z_simple']['S2']:.2f}); "
                    f"E_PNM(0.10) = {lk['predictions']['EPNM']:.2f} vs 11.4 +- 1.0. Without J0614 still p = {row['p_no_J0614']:.3f}. It passes O ({row['split_16O_1p_LDA']:.2f} MeV), G and V",
  "session_source": "research_notes/session_2026_12_baby_universes/inventory/c1_c2_results.json; verification/nvg_heldout_joint_likelihood_audit.py; NVG_ANCHORS_AND_MISSING_ELEMENT_2026_11_14_RU.md sec. 1.1, 5.1"},
 {"id": "K2", "severity": "high",
  "author_claim": "Bridge8 six-nuclei benchmark reported as passing ('all_skins_heavy_positive'); the 48Ca skin is not discussed in the frontier docs",
  "author_source": "verification/nvg_unified_primary_gate_pairing_results.json stage_b1 (its own exp_Delta_R_np_fm = 0.121 for 48Ca)",
  "session_result": f"48Ca skin {skins['Delta_R_np_Ca48_fm']:.3f} fm vs CREX 0.121 +- 0.026 -> z = +{ca48_z:.2f}; the low-density isovector failure (S_2(0.10), K1) is the same sector",
  "session_source": "this inventory (arithmetic on the author's record); the session flagged the isovector sector as fitted, not derived (ANCHORS sec. 1.3 R1, 4.2 item 2)"},
 {"id": "K3", "severity": "high",
  "author_claim": "ell_NVG = 2.2017 km, M_crit = 1.9369 Msun, M_Davies = 2.516 Msun, M_baby = 0.7455 Msun are parameter-free consequences of the frozen model; all 240 LVK remnants have horizons",
  "author_source": "docs/unified/NVG_CYCLE8_* (F7), NVG_CYCLE9_* (F15, F16), NVG_CYCLE10_* (F22)",
  "session_result": "rho_c = U_W(0) is the dilaton potential at W = 0, a point no nuclear or stellar datum reaches (W stays within 0.14 % of W0 up to the maximum-mass star, Paper 2). "
                    "Paper 2's own Migdal-Shifman variants, which leave M_max at 2.097-2.101, give rho_c^(1/4) = 517.0 MeV (curvature matched, exact E_vac = lam W0^4/8) -> "
                    f"M_crit = {c4['vacuum_form_sensitivity']['Migdal-Shifman with NVG curvature, E_vac = lam W0^4/8 (Paper 2, E_vac^1/4 = 517.0 MeV)']['M_crit_a0_Msun']:.3f} Msun, "
                    f"or 250 MeV (SVZ) -> M_crit = {c4['vacuum_form_sensitivity']['Migdal-Shifman with SVZ normalisation E_vac^1/4 = 250 MeV (Paper 2)']['M_crit_a0_Msun']:.2f} Msun "
                    f"(M_crit(a=0.7) = {c4['vacuum_form_sensitivity']['Migdal-Shifman with SVZ normalisation E_vac^1/4 = 250 MeV (Paper 2)']['M_crit_a0.7_Msun']:.1f} Msun, which would make the lightest LVK remnants horizonless); "
                    f"Frontier 4's legacy branch gives {f4['macroscopic_scales']['kappa_g_W04_legacy']['M_crit_Msun']:.3f} Msun. M_crit, M_Davies and M_baby all scale as rho_c^(-1/2): a discrete choice, not a derivation",
  "session_source": "research_notes/session_2026_12_baby_universes/inventory/c4_results.json; docs/unified/NVG_PAPER2_TRACE_ANOMALY_DILATON_2026_11_28_RU.md sec. 2; verification/nvg_frontier4_hayward_qnm_shadow_lisa_results.json"},
 {"id": "K4", "severity": "medium (internal to the frontiers)",
  "author_claim": "GW190425 (3.40 Msun) collapses promptly to a black hole (Frontier 18)",
  "author_source": "docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md F18",
  "session_result": f"with the author's own Kerr-Hayward threshold (F7, reproduced to 4e-11) a 3.1-3.3 Msun remnant is horizonless for chi > {c4['remnants']['GW190425_prompt_collapse']['a_needed_for_horizonless_at_Mlo']:.2f}-{c4['remnants']['GW190425_prompt_collapse']['a_needed_for_horizonless_at_Mhi']:.2f}; "
                    "GW170817's collapse product is horizonless over the whole range and, being above 1.937 Msun, has an ergoregion (F16 instability). 'Black hole' in F18 is undefined in NVG for these remnants",
  "session_source": "research_notes/session_2026_12_baby_universes/inventory/c4_results.json"},
 {"id": "K5", "severity": "low (label)",
  "author_claim": "Frontier 20 'reproduces 293Lv (3.84 pb)'",
  "author_source": "docs/unified/NVG_CYCLE9_SIX_FRONTIERS_2026_11_30_RU.md F20",
  "session_result": f"in the same code 3.84 pb is the 4n channel (292Lv); the 3n channel (293Lv) is {c3['validation']['Lv293_48Ca_248Cm_3n_pb_model']:.2f} pb",
  "session_source": "research_notes/session_2026_12_baby_universes/inventory/c3_results.json validation"},
 {"id": "K6", "severity": "medium (labelling standard)",
  "author_claim": "'zero refit' / 'parameter-free' results; Frontier 19 'S8 = 0.7850 (0.00 sigma)' and 'DESI tension 2.62 -> 0.71 sigma'",
  "author_source": "docs/unified/NVG_CYCLE9_* F19; all frontier headers",
  "session_result": "Bridge8 itself is calibrated on n0, E/A, K, m*/M, J = 31, L = 60 (6 fitted numbers; the isovector J, L are exactly what the session showed the action cannot produce, R1). "
                    "F19's S8 uses a calibrated A = 0.0647 and an optimised (w0, wa): fitted, not held-out. The session's standard labels these 'fitted'",
  "session_source": "NVG_ANCHORS_AND_MISSING_ELEMENT_2026_11_14_RU.md sec. 0 item 2, 1.3, 4.1; BRIEF standards"},
 {"id": "K7", "severity": "note (reconciliation, not a contradiction)",
  "author_claim": "Bridge8 passes 16O spin-orbit and the Vela crust (4.93 %)",
  "author_source": "Frontier 12, Bridge 9A",
  "session_result": f"confirmed for O: 16O 1p = {row['split_16O_1p_LDA']:.2f} MeV (session single-field class: 1.45). Bridge8 contains a chiral scalar of Walecka strength (m*/M = 0.62) "
                    "and a heavy dilaton locked at W0 - the session's 'missing element' item 1 (ANCHORS sec. 4.2). Its pass of O is therefore the standard sigma-omega mechanism, not the single-field NVG action",
  "session_source": "c1_c2_results.json; ANCHORS sec. 4.2"},
]

res = {
 "question": "What interesting physics can be calculated from the combination of the author's new frontiers (Cycles 8-10, Frontier 21, Papers 2-3) and the session's results "
             "(joint held-out likelihood, forward band, anchors), ranked by held-out testability, effect/error and cost; compute the top three that run in < 15 min; flag conflicts.",
 "declared_before_compute": {
  "C1": "pass/fail rule = the session's pre-registered joint verdict (S and O and G and V; prereg sha256 db896ff8...9f78, written 2026-11-06), unchanged; Bridge8 taken exactly as frozen by the author",
  "C2": "prediction table only (no pass/fail); validation: I vs Yagi-Yunes I-Love (fit accuracy ~1 %) and Lattimer-Schutz",
  "C3": c3["declared_before_compute"],
  "C4": "validation target: stored Frontier-7 M_crit(a) table; remnant (M, chi) ranges written in the script before the run",
  "ranking_rule": "1) existing held-out data > scheduled measurement > far future/no channel; 2) effect/error; 3) cost. Tie-break inside tier A: items whose comparison needs extra modelling "
                  "(omega width/polarisation, cumulant acceptance) rank below clean comparisons"},
 "derivation": {
  "C1": "Bridge8 = calibrate_envelope_point(0.16, 0.62, 60, zeta 0.0165) (max relative deviation from the frozen record 3e-13); npe-mu beta table 0.1-12 n0, 520 nodes "
        "(Gibbs check 3.4e-6 spline, HVH 5e-14); SLy crust by eps continuity; static TOV + Hinderer + Hartle-Thorne at NICER spins; S_2(0.10) by finite difference in delta "
        "(closed form agrees to 2e-4 MeV); E_PNM(0.10); SNM fields S = M* - M, V = g_omega A0 for the 16O LDA; ground state by a 321 x 481 (W, Phi) grid + Nelder-Mead at 8 SNM densities, "
        "PNM(0.10) and 44 beta nodes up to n_c(M_max); vacuum by the author's algebraic check",
  "C2": "Hartle slow-rotation I at the 1.338185 Msun star of each EOS through the same crust/TOV",
  "C3": "Frontier-20 excitation function for 50Ti+244Pu with the single P_CN,ref calibrated on 48Ca+249Cf (unchanged)",
  "C4": "Frontier-7 Kerr-Hayward Delta(r) with ell from rho_c; ell ~ rho_c^(-1/2) for the potential variants"},
 "validation": {
  "bridge8_params_vs_frozen_record_max_rel": c1["bridge8_provenance"]["max_rel_dev_vs_frozen_winner"],
  "bridge8_M_max_R14_vs_author": {"this": [row["M_max"], blind["NVG-Bridge8"]["R_of_M"]["1.4"], blind["NVG-Bridge8"]["Lambda_of_M"]["1.4"]],
                                  "author_gate (own crust)": [2.0933, 12.9495, 575.3], "Paper2": [2.097, None, 577.9]},
  "producer_regression_TW99": c1["validation_TW99"],
  "ground_state_functional_consistency_max_rel": c1["ground_state"]["max_functional_consistency_rel"],
  "I_vs_YagiYunes_rel": {k: v["J0737A"]["rel_dev_vs_YagiYunes"] for k, v in blind.items()},
  "I_vs_LattimerSchutz_rel": {k: v["J0737A"]["rel_dev_vs_LS"] for k, v in blind.items()},
  "C3_calibration": c3["validation"],
  "C4_vs_frontier7_max_rel": c4["max_abs_rel_validation"],
  "C4_MS_vs_quartic_exact": "E_vac(MS, curvature-matched) = lam W0^4/8 -> (517.03 MeV)^4, equal to Paper 2's quoted 517.03 MeV"},
 "key_results": [
  f"C1: NVG-Bridge8 (EOS of all Cycle 8-10 nuclear/astro frontiers) fails the session's pre-registered star condition S: chi2 = {row['chi2']:.2f} (nu 8), p = {row['p_chi2_nu']:.4f}; "
  f"J0614 z_PIT = {row['z_PIT_J0614']:.2f} (R_eq(1.44) = {row['R_eq_144_rot']:.2f} km vs 10.29 +1.01/-0.86); S_2(0.10) = {lk['predictions']['S2']:.2f} MeV (z {lk['z_simple']['S2']:.2f}); "
  f"without J0614 p = {row['p_no_J0614']:.3f} (still fails). It passes O (16O 1p = {row['split_16O_1p_LDA']:.2f} MeV), G (global minimum at all 53 checked states) and V. Joint verdict: does not converge.",
  f"C1 ranking context: chi2 Bridge8 {row['chi2']:.2f} vs TW99 11.15, NVG island 13.88, DD-ME2 19.95, quartic NVG 30.82, FSUGold 41.64, NL3 69.46 (same producer).",
  f"C2: J0737-3039A moment of inertia I_A (1e45 g cm^2): Bridge8 {I['NVG-Bridge8']:.3f}, NVG island {I['NVG_island_y0.84']:.3f}, TW99 {I['TW99']:.3f}, FSUGold {I['FSUGold']:.3f}, "
  f"DD-ME2 {I['DD-ME2']:.3f}, NL3 {I['NL3']:.3f}; a J0614-like R = 11 km star gives ~{I_soft:.2f}. A 10 % SKA-era measurement separates Bridge8 from an R = 11 km EOS at "
  f"{(I['NVG-Bridge8']-I_soft)/sig10:.1f} sigma, from TW99 at {(I['NVG-Bridge8']-I['TW99'])/sig10:.1f} sigma. I-Love check within 0.65-0.84 %.",
  f"C2: Bridge8 blind radii R(1.0) = {blind['NVG-Bridge8']['R_of_M']['1.0']:.2f}, R(1.8) = {blind['NVG-Bridge8']['R_of_M']['1.8']:.2f} km, Lambda(1.8) = {blind['NVG-Bridge8']['Lambda_of_M']['1.8']:.0f}; K_sym = {c1['nuclear']['K_sym']:.1f} MeV.",
  f"C3: 244Pu(50Ti,4n)290Lv: model peak {c3['pred_4n_peak_pb']:.2f} pb ({c3['pred_4n_at_Estar42_pb']:.2f} pb at E* = 42) vs measured 0.44 +0.58/-0.28 pb: "
  f"inside the 68 % interval, factor {c3['ratio_pred_peak_over_meas']:.1f} high. If the same factor applies to Z = 120, 138.5 fb -> ~{c3['Z120_rescaled_by_Lv_miss_fb']:.0f} fb.",
  f"C4: Kerr-Hayward thresholds reproduced (4e-11). M_crit(a) = 2.75 (0.6), 3.59 (0.75), 4.09 (0.8), 4.83 (0.85) Msun. GW170817's collapse product is horizonless over the whole plausible (M, chi) box; "
  "GW190425 is horizonless for chi > ~0.7. The horizon scale itself depends on the unconstrained height of the dilaton potential at W = 0: M_crit(a=0) = 1.94 (quartic), 2.74 (Migdal-Shifman, same curvature), 11.7 Msun (SVZ normalisation).",
  f"Records: Bridge8 48Ca skin {skins['Delta_R_np_Ca48_fm']:.3f} fm is {ca48_z:.1f} sigma above CREX; in-medium omega +2.6 % (T) / +7.7 % (L) at n0 (repulsive)."],
 "answer_connection": "not addressed here (causal/ and quantum/); relevant input from this inventory: ell_NVG and M_baby scale as rho_c^(-1/2) and rho_c is not fixed by any datum (K3, C4)",
 "inventory_ranked": inventory,
 "conflicts": conflicts,
 "verdict_text": ("The most testable thing the combined material allows is a held-out check of the EOS that all the new nuclear and astrophysical frontiers stand on. Done: NVG-Bridge8 "
                  "fails the session's pre-registered star likelihood (p = 0.0015) on two separate counts, the J0614 radius and the low-density symmetry energy, and it sits "
                  "2.7 sigma from CREX. It does pass the 16O spin-orbit, ground-state and vacuum conditions, and with the J0614 term removed it is still at p = 0.016. "
                  "So every frontier number that depends on R1.4 ~ 12.95 km or on the low-density isovector sector (crust, skins, r-process, tidal, f_peak) inherits this tension. "
                  "The superheavy model passes its one clean held-out test (50Ti beam on 244Pu, factor 2 high). The black-hole frontiers rest on a vacuum energy no datum fixes: "
                  "M_crit moves from 1.94 to 2.74 or 11.7 Msun under the author's own alternative potentials. The cleanest upcoming test is the J0737-3039A moment of inertia "
                  "(~10 % around 2030): Bridge8 predicts 1.53e45 g cm^2."),
 "caveats": [
  "Measured values for CREX/PREX, Gates 2024, CBELSA/TAPS, STAR, HotQCD/WB curvature, Kramer 2021, Hu 2020, TASCA limit and NR remnant spins are quoted from memory and were not checked offline.",
  "C1 uses the SLy (Read 2009) crust of the producer, not the author's DH-SLy4 crust; R1.4 agrees with the author to 0.003 km and M_max to 0.004 Msun, Lambda_tilde(1.36, q = 1) is 687 here vs 657 in Frontier 18.",
  "Terms 1 (M_max) and 6 (Lambda_tilde) of the likelihood were used by the author's own gate (M_max >= 2.08, Lambda1.4 <= 580), so only terms 2-5, 7, 8 and 16O are strictly held-out for Bridge8; dropping terms 1 and 6 leaves chi2 = "
  f"{row['chi2'] - lk['chi2_terms']['Mmax'] - lk['chi2_terms']['Lt']:.2f} on 6 terms (p = 0.0013 for nu = 6): the rejection does not rest on the gate-used terms.",
  "The ground-state scan is a 2-D grid + local refinement over (W, Phi) with the vector fields on shell; it is a check over the declared nodes, not a proof.",
  "The 'all-|z|<2' part of the rule rejects a correct model ~30 % of the time (session report); here chi2/p alone already fails.",
  "C4 remnant (M, chi) ranges are literature-level ranges, not posteriors; the ergoregion-instability strain is an order-of-magnitude estimate, not a code result.",
  "Evidence weight 0 throughout; nothing was fitted; no tracked file was changed."],
 "interesting_follow_ups": [
  "Run the session's 2000-point NVG prior with the Bridge8 two-condensate structure (chiral scalar + locked dilaton) through the same likelihood: is any member of the author's 8-survivor family at p > 0.05?",
  "Recompute the six-nuclei skins with the session's 16O LDA fields cross-checked, and add 48Ca/208Pb dipole polarisability (existing RCNP/Osaka data) - same isovector sector as K1/K2.",
  "Small-mu_B curvature kappa2 of Frontier 13 vs lattice (minutes).",
  "Fix rho_c by an observable: only a horizon/no-horizon datum near 2-12 Msun (e.g. a BNS collapse product's ringdown in ET/CE) can; until then quote M_crit as a band.",
  "Repeat C3 for 54Cr+238U -> Lv (Dubna SHE Factory) once the published value is checked."],
 "files": {"C1_C2": "research_notes/session_2026_12_baby_universes/inventory/c1_bridge8_heldout.py -> c1_c2_results.json",
           "C3": "research_notes/session_2026_12_baby_universes/inventory/c3_ti50_lv_heldout.py -> c3_results.json",
           "C4": "research_notes/session_2026_12_baby_universes/inventory/c4_kerr_hayward_remnants.py -> c4_results.json",
           "assembly": "research_notes/session_2026_12_baby_universes/inventory/assemble_result.py -> result.json"},
}
(H / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("ok", len(inventory), "candidates,", len(conflicts), "conflicts")
for c in inventory[:12]:
    print(c["rank"], c["id"], "|", c["effect_vs_error"][:200])
