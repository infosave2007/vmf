#!/usr/bin/env python3
"""Collects key numbers from p1..p7 json files and records the verdicts (rules: declared.json). Also counts inputs versus observables (P6)."""
import json, math
L = lambda f: json.load(open(f))
p1, p2a, p2b, p2c, p3, p4, p6, p7 = L('p1_budget.json'), L('p2a_first_attempt.json'), L('p2b_scans.json'), L('p2c_tuning_thresholds.json'), L('p3_entropy.json'), L('p4_screening.json'), L('p6_thawing.json'), L('p7_search.json')
MPL, EB = 2.435e18, 3.2e16
Munit = (EB**2*MPL)**(1/3)                  # c = 1  <->  Q = phidot^4 / Munit^3
fit = p2c['fit_to_quoted_eras']
out = {'units_of_c': {'M for c = 1 (GeV)': Munit, 'effective scale for the fitted c_r (GeV)': Munit/fit['c_r']**(1/3), 'in reduced Planck masses': Munit/fit['c_r']**(1/3)/MPL,
                      'effective scale for the fitted c_m (GeV)': Munit/fit['c_m']**(1/3), 'c_m/c_r': fit['c_m/c_r']}}
ref = p2b['convergence']['rtol=1e-12,max_step=0.25']
out['my_cycle_first_attempt_no_tuning'] = {k: ref[k] for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV(E_b=3.2e16)', 'u_b_next', 'bounce_err_next', 'turn_err')}
out['my_cycle_first_attempt_no_tuning']['max Omega_m'] = ref['peak']['Om_m']; out['my_cycle_first_attempt_no_tuning']['max Omega_r'] = ref['peak']['Om_r']
out['my_cycle_first_attempt_no_tuning']['Delta_N rtol 1e-10 minus rtol 1e-12'] = p2b['convergence']['rtol=1e-10,max_step=0.25']['Delta_N'] - ref['Delta_N']
out['my_cycle_fitted_to_quoted_eras'] = dict(fit['result'], **{'max Omega_m': fit['max Omega_m'], 'c_r': fit['c_r'], 'c_m': fit['c_m'], 'lam': fit['lam']})
out['quoted'] = {'Delta_N': 82.5921, 'N_kin': 6.43, 'N_rad': 48.82, 'N_mat': 8.00, 'N_DE': 19.85, 'z_eq': 5729, 'T_reh': 1.01e12, 'max Omega_m': 0.9953, 'phi_b mod P': 1.30902, 'bounce error': 3.81e-10, 'turnaround error': 1.02e-6}
out['attractor'] = p2b['attractor_summary']
out['thresholds'] = {k: {'c_r': v.get('c_r threshold (upper)', v.get('c_r')), 'T_reh': (v.get('just below') or {}).get('T_reh_GeV(E_b=3.2e16)', v.get('T_reh'))} for k, v in p2c['thresholds'].items()}
out['hierarchy identity'] = {'N_rad = [ln(rho_c/V_DE) - 6 N_kin - 3 N_mat - ln(2 V_mde/V_DE ...)]/4 with the quoted eras': (112*math.log(10) - 6*6.43 - 3*8.00)/4, 'quoted N_rad': 48.82}
# P6 count
inputs = {'functions': ['cuscuton function U(chi) (LQC form chosen)', 'infrared screening function', 'potential V(phi, second field): well, plateau, turn', 'reheating law f(phidot) = phidot^4 (power chosen)'],
          'numbers': ['rho_c (E_b)', 'period P', 'well depth V0', 'slope c_ek', 'turn amplitude A_turn', 'tilt parameter (b/c)', 'plateau height 1e-112', 'dark-energy slope c_de',
                      'c_Gamma,r', 'c_Gamma,m', 'x_s', 'delta_0', 'M_*', 'c4', 'c6']}
obs = {'A_s': 'fit (E_b inside the band 7e15..2e17 GeV, group I)', 'n_s': 'fit of one parameter (group H: window 0.38 percent)', 'f_NL': 'selected point (c_ek, A_turn scanned: sweet spot); not checked here',
       'r': 'prediction, generic to every ekpyrotic scenario (no inflationary tensor modes)', 'z_eq': 'fit by c_Gamma,m; quoted value 5729 is not the measured 3400',
       'Omega_Lambda': 'input: plateau height put in by hand; 1e-112 rho_c is 4.2 times the measured density', 'T_reh': 'free (c_Gamma,r); window from external bounds',
       'w0, wa': 'one-parameter family (c_de); the relation wa = -1.3..-1.5 (1 + w0) and w >= -1 are generic to thawing quintessence', 'GW at GHz': 'generic to any kination (stiff) era; frequency follows from E_b and T_reh; not observable with present detectors',
       'Delta_N, era lengths, gamma': 'not observable'}
out['P6_count'] = {'free functions': len(inputs['functions']), 'free numbers': len(inputs['numbers']), 'inputs': inputs, 'observables': obs,
                   'fitted or put in': ['A_s', 'n_s', 'z_eq', 'Omega_Lambda', 'T_reh'], 'predictions that could fail': ['r about 0', 'w >= -1 and the thawing relation', 'f_NL of order 1 (after the choice of the point)', 'GHz gravitational waves'],
                   'specific to this model (not shared with any thawing quintessence / any ekpyrotic model / any kination era)': [],
                   'my reconstruction needed': '10 potential numbers (V_DE, V0, c_in, c_out, b, P, lam, u_ref, r, u_c) + 2 couplings + rho_c + law'}
out['verdicts'] = {'P1': 'PARTLY_TRUE', 'P2': 'PARTLY_TRUE', 'P3': 'PARTLY_TRUE', 'P4': 'PARTLY_TRUE', 'P5': 'PARTLY_TRUE', 'P6': 'PARTLY_TRUE', 'P7': 'PARTLY_TRUE'}
out['literature_found'] = {q: [(r['id'], r['title'][:80]) for r in v['rows'][:8]] for q, v in p7.items() if v['total']}
json.dump(out, open('summary.json', 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ('units_of_c', 'my_cycle_first_attempt_no_tuning', 'my_cycle_fitted_to_quoted_eras', 'thresholds', 'hierarchy identity')}, indent=1, default=float))
