#!/usr/bin/env python3
"""V7: collects the verifier's results into one file. Verdict rule: declared.json (written before any calculation)."""
import json
L = lambda f: json.load(open(f))
v1 = L('v1_covariant.json'); v1c = L('v1c_turnaround.json'); v1d = L('v1d_widest_case.json'); v2 = L('v2_hl.json'); v3a = L('v3a_index.json')
v3b = L('v3b_deltaN.json'); v4 = L('v4_bounce.json'); v5 = L('v5_consistency.json'); v6 = L('v6_cycles.json')
turn = []
for lab, ws in v1c.items():
    for wn, r in ws.items():
        if 'rows' in r:
            turn.append({'case': lab, 'window': wn, 'r_T': r['r_T=Hdot/P'], 'max_frozen': max(x['max_frozen'] for x in r['rows']), 'E_wkb_max': max(x['E_wkb'] for x in r['rows'])})
for lab, r in v1d.items():
    if 'rows' in r:
        turn.append({'case': lab, 'window': '', 'r_T': r['r_T=Hdot/P'], 'max_frozen': max(x['max_frozen'] for x in r['rows']), 'E_wkb_max': max(x['E_wkb'] for x in r['rows'])})
fn = [r for r in v3b['runs'] if 'fNL' in r and r['w'] == 0.3]
out = {
 'verdict_overall': 'CONFIRMED_WITH_CAVEAT',
 'per_claim': {
  'Y1': {'builder': 'PARTLY_TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT',
         'basis': 'covariant Newtonian-gauge derivation equals the builder A and B/A exactly at 6 random rational points (one at H = 0): %s; 12 own backgrounds' % v1['all_equal'],
         'max_frozen_all_cases': max(t['max_frozen'] for t in turn), 'max_E_wkb_all_cases': max(t['E_wkb_max'] for t in turn), 'table': turn,
         'GR_control': v4['GR_control_turnaround_fixed[-3,0.3]tau']['rows']},
  'Y2': {'builder': 'PARTLY_TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT',
         'phi_slices': {k: v2[k] for k in ('P_variant_A_minus_A0', 'P_variant_B_minus_B0_minus_a3cHL', 'same_with_Hdot=rP', 'same_at_r=-1/3_over_(P c6/M^4)', 'P_variant_omega2_UV_leading_over_kappa^6 (H != 0)')},
         'chi_slices': {k: v2[k] for k in ('C_variant_A', 'C_variant_A_at_H=0_minus_A0', 'C_variant_omega2_UV_at_H=0_leading_over_kappa^4', 'C_variant_omega2_UV_leading_over_kappa^6',
                                            'C_variant_omega2_UV_leading_over_kappa^2 (H != 0, c6 != 0)', 'C_variant_A_negative_fraction_random_sample')},
         'ghost_band': v5['C_variant_ghost_band']},
  'Y3': {'builder': 'PARTLY_TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT', 'index_runs': v3a['runs'], 'planck_window': v3a['planck_window'],
         'fNL_deltaN_w0.3': [{k: r[k] for k in ('c', 'V1', 'beta', 'N_chi', 'fNL')} for r in fn], 'amplitude': v5['amplitude_estimate']},
  'Y4': {'builder': 'TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT', 'bounce_and_cycle': {k: {'dN': v['dN_cycle'], 'bounce': v['bounce']['rows'], 'cycle': v['whole_cycle']['rows']} for k, v in v4.items() if k.startswith('L=')}},
  'Y5': {'builder': 'PARTLY_TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT', 'arithmetic': {k: v for k, v in v5.items() if not isinstance(v, (list, dict))}, 'G_cosmo': v5['G_cosmo_two_definitions_at_rho=1e-4']},
  'Y6': {'builder': 'PARTLY_TRUE', 'verifier': 'CONFIRMED_WITH_CAVEAT', 'L_scan': [{'L': r['L'], 'dN': r['dN'][-1] if r['dN'] else None} for r in v6['L_scan']],
         'dlnDN_dL': v6['dlnDN_dL_local'], 'extrapolation': v6['extrapolation'], 'radiation_ln_ratio': v6['radiation']['ln_ratio_rho_r_successive_turnarounds'], 'minus4dN': v6['radiation']['minus4_dN'],
         'integrators': {k: v['dN'] for k, v in v6['integrators'].items()}}},
 'deviations_from_my_declaration': [
  'v1b first version (start at x0 = -0.45 L, t_max = 3e6) did not finish in 600 s and was killed; replaced by a cycle-limited scan from x0 = -3.0',
  'relative constraint in v1b divides by 3H^2 + |f| and is meaningless at H = 0; v6 reports |3H^2 - f|/rho (max 7e-7, set by atol of phi)',
  'the (delta phi, delta phidot) reduction of the Newtonian system has a pole at kappa^2 = P; the integrator uses (Psi, delta phi), which is regular',
  'GR control failed inside v1c (window start before run start); done in v4',
  "the 'full' window for L = 12.3 did not finish in 15 minutes and was skipped",
  's = 0.01, rho_w = 1000 rho_t failed in v1c because the slow-roll start iteration did not converge (constraint off by 1e-6); start solver replaced by brentq, case rerun in v1d (audit: all other cases had C = 0)',
  'stress background S4 (negative-potential turnaround with rho_t = 0) was declared and NOT done',
  'v3b first run stopped the integration at t = 0 (crunch of the kinetic phase is later); fixed. The w = 0.6 rows of v3b are not reliable (noise in the second derivative) and are not used',
  'v2b ghost-band example used a grid too coarse to see the band (None); edges computed with brentq in v5',
  'declared singular-value measure was not used; frozen-mode maximum, response to zetadot and WKB exponent were used',
  'HL chi-foliation variant, f_NL by delta N and the radiation run are additions to the builder task'],
 'builder_file_issues': [
  'H_perturbations_uv/y3b_spectrum.json holds the first k grid (1e-3..1e-1): n_s_curvature = 0.95636, n_t = 2.334, local n_s down to 0.896. The reported 0.965053 is in y3c_sensitivity.json (grid 10^-4.5..10^-2). The r(k) range quoted by the builder (7e-9..5e-4) is from the first grid; on the grid of the reported n_s it is 3.6e-12..1.3e-6.',
  'Planck window width in b: file value 0.00381 (0.38 percent), text says 0.39 percent',
  "the statement 'frozen mode changes by at most 2 percent' holds for data set 2 to 3 tau before H = 0; with data set inside the band I get up to 1.65 (rho_w <= 100 rho_t) and 3.8 (s = 0.01, rho_w = 1000 rho_t)"]
}
json.dump(out, open('v7_summary.json', 'w'), indent=1)
print('max frozen', out['per_claim']['Y1']['max_frozen_all_cases'], 'max E', out['per_claim']['Y1']['max_E_wkb_all_cases'])
print([(r['c'], r['V1'], r['beta'], round(r['fNL'], 2)) for r in fn])
