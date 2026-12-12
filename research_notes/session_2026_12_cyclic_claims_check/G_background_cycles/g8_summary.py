#!/usr/bin/env python3
"""X8: verdicts by the rules of declared.json, deviations from the declaration, key numbers. Reads the other json files."""
import json
J = lambda f: json.load(open(f))
g1, g2b, g2c, g2d, g2e, g3, g4, g5, g5b, g6, g7 = (J('g1_consistency.json'), J('g2b_cycles.json'), J('g2c_scans.json'), J('g2d_attractor.json'), J('g2e_circle_map.json'),
                                                    J('g3_radiation.json'), J('g4_gr_turnaround.json'), J('g5_lattice.json'), J('g5b_floquet.json'), J('g6_shear.json'), J('g7_nvg_lit.json'))
out = {}
out['verdicts'] = {
 'X1': 'PARTLY_TRUE', 'X2': 'PARTLY_TRUE', 'X3': 'PARTLY_TRUE', 'X4': 'PARTLY_TRUE', 'X5': 'FALSE', 'X6': 'NOT_CHECKABLE', 'X7': 'TRUE', 'X8': 'PARTLY_TRUE'}
out['key_numbers'] = {
 'exp(-3*73.4161)': g1['gamma']['exp(-3*73.4161)'], 'exp(73.4)': g1['growth']['exp(73.4)'],
 'lattice implied net e-folds per cycle (a^-2, 8 cycles)': g1['lattice']['1e-5']['per cycle for 7 and 8 cycles (a^-2)'][1],
 'LQC coupling at 1e-4': g1['G_eff_LQC']['x = rho/rho_c = 1e-4'],
 'first attempt (declared parameters) Delta N': g2b['tolerance_study']['rtol=3e-14']['Delta_N cycles 2..25: mean, max-min'][0],
 'first attempt residual, 25 cycles': g2b['tolerance_study']['rtol=3e-14']['max_abs_residual'],
 'sigma tuned for 73.4161': g2c['tuned_to_73.4161']['sigma_star'], 'dDeltaN/dsigma': g2c['tuned_to_73.4161']['dDeltaN/dsigma'],
 'relative precision of sigma for 6 digits of Delta N': g2c['tuned_to_73.4161']['relative'],
 'Delta N versus sigma': {k: v.get('Delta_N_last') for k, v in g2c['sigma_scan'].items()},
 'Delta N versus P (sigma = 0.30)': {k: [v.get('Delta_N_last'), v.get('Delta_phi/P last')] for k, v in g2c['P_scan_fixed_sigma_0.30'].items()},
 'Delta N versus contrast': {k: v.get('Delta_N_last') for k, v in g2c['contrast_scan'].items()},
 'circle map: starts converged within 3 cycles': [g2e['starts'], g2e['number of starts farther than 1e-6 from the fixed point after 1, 2, 3, 4 cycles']],
 'return-map slope equals exp(-3 Delta N)': {k: [v['true homogeneous perturbation: return-map slope (each patch with its own H)'], v['exp(-3 Delta_N)']] for k, v in g5b.items() if isinstance(v, dict)},
 'fixed-H Floquet multiplier of the test field': {k: v['max |eigenvalue| (growth of delta phi per cycle at fixed H(t))'] for k, v in g5b.items() if isinstance(v, dict)},
 'reheating: Delta N versus Gamma0': {k: (v['Delta_N per cycle'][-1] if 'Delta_N per cycle' in v else None) for k, v in g3['reheating_scan'].items()},
 'reheating: e-folds of radiation domination': {k: (v['e-folds of radiation domination'][-1] if 'Delta_N per cycle' in v else None) for k, v in g3['reheating_scan'].items()},
 'chidot at turnaround (LQC)': g4['B_tuned_cycle']['chidot at the 4 turnaround events (exact formula 2 x phidot^2)'],
 'min chidot on solver steps': g4['B_tuned_cycle']['min chidot on solver steps (what a printed "min Psidot" would show)'],
 'G_R at r = -1/3': g4['A_symbolic']['G_R at r = -1/3'],
 'NVG': {k: g7['NVG_scales'][k] for k in ('rho_c = lambda W0^4/4 [GeV^4]', 'rho_c^(1/4) [MeV]', 'contrast rho_c/rho_DE', 'e-folds from reheating at T_max to today (a ~ g*s^(-1/3)/T)')}}
out['missing_steps_X8'] = {
 '1 potential recovering GR at low density': 'BY_CONSTRUCTION: the LQC function gives 1 - rho/rho_c (4 digits at 1e-4, 3.6 digits on my plateau); 12 digits need another function (n >= 4) or another scale',
 '2 turnaround in the same equations, several bounces': 'BY_CONSTRUCTION: periodic continuation of U through theta = 2 pi n (degenerate point of the cuscuton equation) plus a negative well in V put in by hand; 25 cycles in my run',
 '3 derived net Delta N > 0': 'BY_CONSTRUCTION: Delta N > 0 does follow once the scalar has a plateau, and the cycle is an attractor with multiplier exp(-3 Delta N); the value is a dial (sigma, P, V_DE, Gamma0)',
 '4 entropy production and gamma in the same model': 'NOT_CLOSED: no matter, no dissipative term; gamma multiplies nothing. My added reheating term closes a cycle but is phenomenology',
 '5 perturbations at all k, many cycles, second field': 'NOT_MY_SCOPE (other builders). Background remark: a test-field lattice at fixed averaged H(t) does not reproduce the k -> 0 limit',
 '6 anisotropy beyond Bianchi I': 'NOT_CHECKABLE: one sentence, no numbers. My Bianchi IX reduction: curvature above about 1e-3 rho_c at the bounce removes or shortens the plateau',
 '7 U and rho_c from the NVG action': 'NOT_CLOSED: stated by the author of V2 (rho_c from outside); no NVG quantity enters',
 '8 UV completion of the root and passage through X = 0': 'NOT_MY_SCOPE for the dispersion relations. Background: with the LQC law the turnaround IS the point X = 0; with min Psidot > 0 the turnaround is not GR (G_R = 1/4 if r = -1/3)'}
out['counts'] = {'CLOSED': 0, 'BY_CONSTRUCTION': 3, 'NOT_CLOSED': 2, 'NOT_MY_SCOPE': 2, 'NOT_CHECKABLE': 1}
out['deviations_from_declaration'] = [
 'kappa changed from 150 to 20 after attempt 1 showed trapping for 0.4 <= sigma <= 0.7 (g2c_attempt1_trap.json). Attempt 1 at the declared sigma = 0.30 worked without any change (Delta N = 141.83).',
 'sigma was scanned and root-found to hit 73.4161 (declared in advance as a tuning measurement).',
 'low-Delta-N backgrounds were made by shortening P (6.0, 6.5) at sigma = 0.30, not by raising sigma as declared: sigma is bounded by 0.89.',
 'phidot perturbations were applied at the point K = V on the plateau with theta re-solved from the constraint, because at the bounce section phidot is fixed by phi.',
 'the lattice tables hold 7 full cycles (the 8th bounce is the stop event); the tuned background was run for 2 cycles only (gradient energy reaches 1e-131).',
 'Bianchi IX was run through 2 to 6 cycles instead of one contraction; reheating value Gamma0 = 10 was added to find where the cycle breaks.',
 'X5: the declared rule gives FALSE because gradient energy grows on my low-Delta-N backgrounds at 1e-5 and 1e-3; the quoted numbers themselves are not checkable.',
 'the task text speaks of six missing steps; REPORT_RU.md lists eight; all eight are classified.']
out['not_checked'] = ['files and parameters of V2 (not available)', 'two-field conversion, n_s, n_t, r', 'Horava-Lifshitz dispersion relations', 'contrast above 1e6 in the ODE runs (real values 1e45 to 1e112)',
                      '3+1 inhomogeneous dynamics; the lattice is a test field', 'effective anisotropic LQC (only the cuscuton theory own Bianchi IX reduction)', 'quantum or perturbative consistency of the passage through theta = 2 pi n']
json.dump(out, open('summary.json', 'w'), indent=1)
print(json.dumps(out['key_numbers'], indent=1)[:5000])
