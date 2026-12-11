"""Collect candidate A results into results.json (criteria verdicts with numbers)."""
import json, numpy as np
f1 = json.load(open('a1_flrw_bounce.json')); f2 = json.load(open('a2_ks_interior.json'))
f3 = json.load(open('a3_exterior.json')); f4 = json.load(open('a4_healthy_extensions.json'))
ks = {}
for k, v in f2['results'].items():
    rs = v['r_s_km']
    T_h_to_075 = (np.pi / 2) * rs - v['T_GR_to_singularity_km']
    ks[k] = {'b_at_first_|chi|=K_max_km': v['b_at_first_|chi|=K_max_km'], 'b_at_stop_km': v['final']['b_km'],
             'Kretschmann_at_stop_km^-4': v['K_max_kretschmann_km^-4'], 'Kretschmann_slope_vs_b': v['kretschmann_vs_b_loglog_slope_last_decade'],
             'b*theta_b_at_stop': v['final']['b_km'] * v['final']['tb'], 'psi_windings': v['n_psi_windings'],
             'proper_time_horizon_to_stop_s': (T_h_to_075 + v['final']['T_km']) / 2.998e5,
             'proper_time_GR_horizon_to_singularity_s': np.pi / 2 * rs / 2.998e5,
             'time_to_b=0_after_stop_km': abs(v['final']['b_km'] / v['final']['tb'] / v['final']['b_km']) if False else v['final']['b_km'] * np.sqrt(3)}
res = {
 'C1': {'result': 'PASS', 'law_symbolic_residual': f1['law']['H2_minus_law'], 'numeric_residual': f1['numeric_bounce']['radiation_only']['max_rel_residual_H2_law']},
 'C2': {'result': 'FAIL', 'ks': ks},
 'C3': {'result': 'OPEN', 'cassini_bound_s2': f3['Sun_surface (Cassini, impact ~R_sun)']['s2'], 'sun_limit_region_m': f3['Sun_centre']['r_limit_m'],
        'NS_limit_region_km': f3['NS_centre']},
 'C4': {'result': 'FAIL', 'cs2': f1['stability']['cs2_of_x'], 'A': f1['stability']['A_of_x'], 'scan_fully_healthy': f4['scan']['n_fully_healthy']},
 'C5': {'result': 'PASS', 'c_T': 'exactly 1: K = d ln sqrt(h)/dt + D_i N^i is blind to unimodular TT modes'},
 'C6': {'result': 'PASS', 'dH_over_H_1MeV': f1['numbers']['dH_over_H_BBN']},
 'C7': {'result': 'PASS (base) / FAIL (any repair of C4)'},
 'verdict': 'FAIL'}
json.dump(res, open('results.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
