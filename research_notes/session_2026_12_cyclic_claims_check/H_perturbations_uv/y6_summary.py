#!/usr/bin/env python3
"""Y6: collect the numbers used in the report from the result files (no new calculation) and the literature notes."""
import json
L = lambda f: json.load(open(f))
a2, b1, c1, d1, e1 = L('y2_action_hl.json'), L('y1b_cs2_map.json'), L('y1c_uv_transfer.json'), L('y1d_modes.json'), L('y1e_small_s.json')
ks, sp_, sens, cons, lsc = L('y2b_kstar.json'), L('y3b_spectrum.json'), L('y3c_sensitivity.json'), L('y5_consistency.json'), L('y1a2_L_sensitivity.json')
out = {
 'Y1': {'band_at_turnaround_instant (kappa/sqrt(P_T))': {s: b1[s]['band_at_turnaround_instant_kappa/sqrt(P_T)'] for s in b1},
        'analytic_band_edge_s=1/3': ks['band_edge_kappa/sqrtP_at_r=-1/3'],
        'worst_WKB': {s: b1[s]['worst_mode'] for s in b1},
        'negative_interval_in_tau_for_kappa->0': {s: b1[s]['rows'][0]['negative_interval_rel_turnaround_in_tau'] for s in b1},
        'E_wkb_slope_small_kappa (E/kappa_tau)': {s: b1[s]['rows'][6]['E_wkb_turnaround_window_3tau']/b1[s]['rows'][6]['kappa_T/sqrt(P_T)'] for s in b1},
        'actual_frozen_mode_max_abs_zeta': {s: e1[s]['worst_actual'] for s in e1},
        'beta2_turnaround_window': {s: [(r['kappa_T/sqrt(P_T)'], r.get('beta2')) for r in d1[s]['turnaround']] for s in d1},
        'uv_scaling_limit_beta2': [(r['s=f_prime=-Hdot/P'], r['beta2']) for r in c1['rows']],
        'whole_cycle_frozen (s=1/3)': [(r['kappa_T/sqrt(P_T)'], r['frozen_zeta_out_over_in'], r['entropic_frozen_out_over_in']) for r in d1['s=0.3333']['whole_cycle']['rows']],
        'dN_cycle_vs_L': lsc['dN_vs_L'], 'dlnN_dL': lsc['d ln(dN)/dL between last two']},
 'Y2': {'A_depends_on_c4_c6': a2['A_depends_on_c4_c6'], 'constraints_depend': a2['constraints_depend_on_c4_c6'], 'B_HL': a2['B_HL_part'],
        'UV_Hnonzero_over_kappa6': a2['omega2_HL_UV_H_nonzero_leading'], 'UV_H0_over_kappa4': a2['omega2_HL_UV_at_H0_leading_over_kappa^4'],
        'at_r=-1/3_minus_quoted': a2['same_at_r=-1/3_minus_(32/3) P c6/M^4'], 'at_r=-1': a2['same_at_r=-1 (GR turnaround)'], 'kstar_rows': ks['rows']},
 'Y3': {'baseline_first_grid': {k_: sp_[k_] for k_ in ('n_s_entropy', 'n_s_curvature', 'n_t_at_ek_end', 'n_t', 'r_of_k', 'r_slope')},
        'scan_Delta': [(r['Delta'], r['n_s_curvature'], r['n_s_analytic']) for r in sens['scan_Delta']],
        'derivatives': {k_: sens[k_] for k_ in ('dns_dDelta_fit', 'dns_db_at_fixed_c', 'dns_dc_at_fixed_b', 'dns_dc_at_c=5.07 (finite difference 4..6)')},
        'other_parameter_shifts': sens['shift_of_ns_from_other_parameters'], 'amplitude_ratios': sens['amplitude_ratio_from_other_parameters'],
        'Delta_solutions': sens['Delta_solutions'], 'Planck_window_width_in_b_over_c': sens['Planck_window_width_in_b_over_c'],
        'width_for_5_digits': sens['width_in_b_over_c_for_5_digits_0.96510'], 'amplitude': sens['amplitude']},
 'Y4': {'bounce_rows (s=1/3)': [(r['k/(a_b sqrt(rho_c))'], r['frozen_zeta_out_over_in'], r['entropic_frozen_out_over_in']) for r in d1['s=0.3333']['bounce']['rows']],
        'cs2_bounce_window_min_max (kappa_T units)': [(r['kappa_T/sqrt(P_T)'], r['min_cs2_bounce_window'], r['max_cs2_bounce_window']) for r in b1['s=0.3333']['rows']][::3]},
 'Y5': cons,
 'literature': {
  'hep-th/0702153 Lehners, McFadden, Turok, Steinhardt': 'eq. (3.39): n_s - 1 = 2/eps - eps_N/eps^2; eq. (5.1): n_s - 1 = 2/eps - d ln eps/dN; eq. (5.3): 4(1+gamma^2)/(c^2 M_Pl^2) - 4 c_phi/c^2; range 0.97 < n_s < 1.02 for the simplest models (two fields with steep negative potentials, canonical kinetic terms)',
  '1310.8133 Fertig, Lehners, Mallwitz': 'eq. (11): n_s = 1 - 2 Delta eps/(eps - 1), Delta = b/c - 1, exact for constant eps; eq. (21) with varying eps; no intrinsic non-Gaussianity of entropy perturbations (delta s^(2) = 0)',
  '1404.1265 Ijjas, Lehners, Steinhardt': 'eq. (13): n_S - 1 = 3 - 2 nu; for any V there is a kinetic coupling Omega^2 giving exact scale invariance; abstract: f_NL ~ 5 from conversion',
  '0804.1293 Lehners, Steinhardt': 'conversion during ekpyrotic phase: f_NL of order -eps_ek (table: -40 .. -160), disfavoured; kinetic conversion: f_NL = O(10..100) depending on kappa_3 sqrt(eps)',
  '1905.05697 Planck 2018 IX': 'f_NL local = -0.9 +- 5.1 (68 %); sec. 8.4: ekpyrotic conversion ruled out; kinetic conversion f_NL = (3/2) kappa_3 sqrt(eps) +- 5 constrains kappa_3',
  '1807.06211 Planck 2018 X': 'n_s = 0.9649 +- 0.0042 (68 %); r_0.002 < 0.10, < 0.056 with BK15',
  '2010.06645 Kim, Geshnizjani': 'single-field cuscuton bounce gives a strongly blue spectrum; scale-invariant entropy modes need a kinetically coupled spectator; tensors strongly blue and unobservable',
  '2503.01992 Dehghani, Geshnizjani, Quintin (abstract)': 'no strong coupling through the cuscuton bounce in models with GR limit; non-Gaussianity may come only from conversion',
  '0907.5201 Afshordi': 'low-energy limit of non-projectable Horava-Lifshitz gravity is the quadratic cuscuton; |lambda - 1| < 0.014; lambda < 1 may have a non-perturbative UV instability',
  '1612.01824 Bhattacharyya, Coates, Colombo, Gumrukcuoglu, Sotiriou': 'the cuscuton is NOT equivalent to (a corner of) Horava gravity; common features: instantaneous (elliptic) mode and preferred foliation',
  '0905.2579 Charmousis, Niz, Padilla, Saffin (abstract)': 'Horava gravity: strong coupling down to the deep infrared; no perturbative GR limit',
  '0906.3046 Blas, Pujolas, Sibiryakov (abstract)': 'extra scalar mode: fast short-distance instabilities and very low strong-coupling scale; projectable version: caustics and low strong-coupling scale',
  '0909.3525 Blas, Pujolas, Sibiryakov': 'healthy extension needs terms with a_i = d_i ln N, which are absent in the reported addition (only R3^2 and (grad R3)^2)',
  '0911.1299 Papazoglou, Sotiriou / 0912.0550 Blas, Pujolas, Sibiryakov (abstracts)': 'dispute on strong coupling of the extended model; resolution requires a bound on the scale of the UV modification',
  '1007.3503 Blas, Pujolas, Sibiryakov (abstract)': 'only the non-projectable healthy extension is free from instabilities and strong coupling',
  '1010.5249 Pospelov, Shang (abstract)': 'Lorentz violation leaks into matter; protected only by Lambda_HL^2/M_P^2 with wide scale separation and extra terms',
  '2609.35222 Afshordi, Giesel (full text fetched)': 'cuscuton reproduces H^2 = rho(1 - rho/rho_c)/(3 M_p^2) for matter obeying NEC; "This equivalence does not establish agreement of the inhomogeneous theories or their perturbations"; no turnaround or cycle in the abstract',
  'from memory (not fetched)': 'numerical bounds on M_star (1e10 GeV, 1e15..1e16 GeV, 1e-2 eV); H0 and M_Pl values; Boyle-Steinhardt-Turok tensor amplitudes'}
}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('Y1', 'Y4')}, indent=1)[:6000])
