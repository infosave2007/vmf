#!/usr/bin/env python3
"""Collects the verifier's key numbers into summary.json (reads the result files of the other scripts; no new physics)."""
import json, math
L = lambda f: json.load(open(f))
b1 = L('v1_budget.json'); a = L('v2a_first_attempt.json'); cv = L('v2b_convergence_attractor.json'); kn = L('v2c_knobs.json'); th = L('v2d_threshold.json')
fd = L('v2e_fits_delay.json'); en = L('v3_entropy.json'); sc = L('v4_screening.json'); gw = L('v6_gw.json'); tw = L('v6b_thawing.json')
s = {}
c = a['cycles'][-1]
s['P1'] = {k: b1[k] for k in ('V_DE_quarter_meV_quoted', 'rho_L_real_quarter_meV', 'V_DE_over_real_rho_L', 'real_hierarchy_orders_rhoL_over_rho_c', 'N_Treh_to_today_real', 'N_rad_pure_a4_zeq_5729',
                             'identity_N_rad_from_hierarchy', 'identity_exact_boundaries_lnV_over_rhoc_log10', 'sum_minus_DeltaN (contraction e-folds)', 'N_kin_needed_for_Treh_1.01e12', 'T_reh_from_N_kin_6.43_GeV',
                             'max_Omega_m_for_N_mat_8.00', 'model_z_eq_implied_by_N_mat_8.00_and_constant_DE', 'gamma_exp_-3DN', 'E_b_where_H_b_equals_Mstar')}
s['P1']['contraction_efolds_vs_entry_slope_my_model'] = {k: kn[k]['N_contraction'] for k in ('c_in 6', 'base', 'c_in 10', 'c_in 14')}
s['P2_first_attempt_as_declared'] = {k: c[k] for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV')}
s['P2_convergence'] = {k: {q: cv[k][q] for q in ('spread_DeltaN_cycles2to5', 'spread_u_b', 'max_bounce_err', 'max_turn_err', 'maxres_T')} | {'Delta_N': cv[k]['last']['Delta_N']} for k in cv if k.startswith('rtol')}
at = [r for r in cv['attractor'] if 'last_DeltaN' in r]
s['P2_attractor'] = dict(n_starts=len(cv['attractor']), n_converged=len(at), spread_last_DeltaN=max(r['last_DeltaN'] for r in at) - min(r['last_DeltaN'] for r in at),
                         spread_last_u_b=max(r['last_u_b'] for r in at) - min(r['last_u_b'] for r in at), first_cycle_DeltaN_range=[min(r['first_cycle_DeltaN'] for r in at), max(r['first_cycle_DeltaN'] for r in at)])
g = lambda n, k: kn[n].get(k)
s['P2_knobs'] = {n: {k: g(n, k) for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV')} for n in kn}
s['P2_thresholds'] = {n: {k: v for k, v in th[n].items() if k != 'grid'} for n in th}
s['P2_fit_to_quoted'] = {k: fd['fit_to_quoted_eras'][k] for k in ('c_r', 'c_m_over_c_r', 'P', 'windows_for_last_quoted_digit')} | {k: fd['fit_to_quoted_eras']['result'][k] for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV')}
s['P2_fit_to_real_inputs'] = {k: fd['fit_to_real_inputs'][k] for k in ('c_r', 'c_m_over_c_r', 'V_DE', 'T_today_K', 'S_Hubble_today', 'cycle')}
s['P2_timing'] = fd['timing']
s['P3'] = dict(rows=en['base']['rows'][1:3], entropy_per_cycle_spread=en['entropy_per_cycle_spread_cycles2to5'], S_H_spread=en['S_Hubble_today_spread_cycles2to5'], time_reversal=en['time_reversal'])
s['P4'] = {k: sc[k] for k in sc}
s['P6_gw'] = {k: gw[k]['obs'] for k in gw if k != 'constants'}
s['P6_gw']['quoted'] = dict(f_GHz=5.18, Omega_h2=2.23e-11, T_reh_min=2.20e8, T_reh_max=1.54e14)
s['P6_thawing'] = dict(quoted_pairs=tw['quoted_pairs'], DESI_DR2=tw['DESI_DR2'], coefficient=tw['scherrer_sen_coefficient_at_0.685'])
json.dump(s, open('summary.json', 'w'), indent=1, default=float)
print('summary.json written;', len(json.dumps(s)), 'bytes')
print(json.dumps(s['P2_thresholds'], indent=0, default=float)[:1500])
print(s['P2_attractor']); print(s['P2_convergence'])
