#!/usr/bin/env python3
"""D8: collect verdicts and key numbers from the json files of this directory."""
import json
L = lambda f: json.load(open(f))
d3, d5b, d5c, d7, d6, d3c = L('d3_bounce.json'), L('d5b_modes.json'), L('d5c_longrun_modes.json'), L('d7_repo_model.json'), L('d6_cycle.json'), L('d3c_inferred_check.json')
m = d3['main_run']
out = {
 'verdicts': {'D1': 'TRUE', 'D2': 'TRUE', 'D3': 'PARTLY_TRUE', 'D4': 'PARTLY_TRUE', 'D5': 'PARTLY_TRUE', 'D6': 'FALSE', 'D7': 'PARTLY_TRUE', 'D8': 'PARTLY_TRUE'},
 'own_run': {k: m[k] for k in ('max_friedmann_residual', 'min_denominator', 'min_chidot', 'bounce', 'bounce_window', 'w_phi_max', 'w_eff_max_contraction_before_window')},
 'own_run_F15.6': [r for r in m['H_growth_table'] if r['F'] == 15.6][0],
 'free_scalar_F15.6': [r for r in d3['control_free_scalar']['H_growth_table'] if r['F'] == 15.6][0],
 'inferred_parameters_of_reported_run': d3c,
 'gauss_window_IR': [r for r in d5b['gauss_well']['per_k'] if r['k'] in (0.001, 1.0, 100.0)],
 'gauss_long_run_growth': {k: [(r['k'], r['exponent'], r['A: max|zeta|']) for r in d5c[k]['rows']] for k in ('free_T80', 'free_T1000', 'free_T10000', 'well_T10000')},
 'repo_model_free': {k: d7['runs']['free'][k] for k in ('bounce', 'NEC_violating_window (rho > rho_c/2)', 'max_friedmann_residual', 'late: 3H^2/rho_phi at end')},
 'repo_model_cs2_range_after_turnaround': [(r['k'], r['cs2_min'], r['cs2_max']) for r in d7['runs']['well']['perturbations_restricted_theta>0.3']],
 'cycle': {'gauss_H_positive_forever': d6['free']['H_stays_positive'], 'periodic_demo_DeltaN_per_cycle': d6['periodic_potential_demo']['free']['Delta N per cycle'][:3]},
 'deviations_from_declaration': [
   'd5c first version (direct background evaluation in the mode ODE) was stopped for run time and replaced by a splined version; physics unchanged',
   'd6 periodic-potential demonstration and d3c inferred-parameter cross-check were added after the declaration',
   'repo-function run: the declared anchor gives a history with an earlier GR-type turnaround (rho_phi = 0) and an earlier bounce; statistics for perturbations are also given restricted to theta > 0.3',
   'singular value of the window transfer matrix uses variables (zeta, Pi*dt/A(t1)); it grows with k for trivial WKB reasons and is not used as an instability measure',
   'w_eff maximum is reported on the contraction side before the NEC-violating window only']}
json.dump(out, open('d8_summary.json', 'w'), indent=1)
print('ok', out['own_run_F15.6'], out['free_scalar_F15.6'])
