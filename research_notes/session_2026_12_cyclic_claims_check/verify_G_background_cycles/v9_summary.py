#!/usr/bin/env python3
"""v9: verifier summary (verdicts by the rule in declared.json, numbers taken from the json files of this directory)."""
import json
J = lambda f: json.load(open(f))
b = J('v2b_scans.json'); c = J('v2c_attractor.json'); r3 = J('v3_radiation.json'); v4 = J('v4_gr_turnaround.json'); v4b = J('v4b_screened.json')
fl = J('v5a_floquet.json'); flm = J('v5c_floquet_mid.json'); v8 = J('v8_ir_modes.json'); bn = J('v2d_builder_numbers.json')
out = {'overall': 'CONFIRMED_WITH_CAVEAT',
 'per_claim': {
  'X1': {'builder': 'PARTLY_TRUE', 'verifier': 'PARTLY_TRUE', 'files': ['v1_arithmetic.json', 'v5b_lattice_big.json', 'v5c_floquet_mid.json'],
         'caveat': 'the inference 0.49 e-folds per cycle assumes a mode multiplier of 1; with the test-field multiplier l the same quoted decline needs Delta N = 0.487 + ln|l|'},
  'X2': {'builder': 'PARTLY_TRUE', 'verifier': 'PARTLY_TRUE', 'files': ['v0_covariant_derivation.json', 'v2a_first_attempt.json', 'v2b_scans.json', 'v2c_attractor.json', 'v2d_builder_numbers.json'],
         'numbers': {'A first attempt Delta_N': 49.648988, 'B first attempt Delta_N': 79.354514, 'fit': {k: {'sigma_star': v['sigma_star'], 'dlnDeltaN/dlnsigma': v['dlnDeltaN/dlnsigma'],
                     'relative precision for six digits': v['relative precision of sigma for Delta N to 1e-4 (six digits)'], 'relative precision for +-1 e-fold': v['relative precision of sigma for Delta N within 1 e-fold']} for k, v in b['fit_to_73.4161'].items()},
                     'multiplier ratio numeric/analytic': {k: v['multiplier']['ratio numeric/analytic (eps=1e-5)'] for k, v in c.items() if isinstance(v, dict) and 'multiplier' in v and v['multiplier']['Delta_N'] < 3},
                     'global starts': c['global summary'], 'builder numbers by my integrator': {k: v.get('mine Delta_N per cycle', v.get('mine', v.get('mine Delta_N last 3'))) for k, v in bn.items() if k.startswith('builder')}, 'mpmath cross-check': bn.get('mpmath Taylor cross-check (potential A, P = 7, 30 digits, tol 1e-22)')},
         'caveat': 'V periodic in phi is needed only for monotonic phi, not for a cycle (potential B). Six digits of Delta N need seven digits of sigma, but Delta N within one e-fold needs sigma only to 1.5 to 1.9 percent: a chosen number, not a fine tuning.'},
  'X3': {'builder': 'PARTLY_TRUE', 'verifier': 'PARTLY_TRUE', 'files': ['v3_radiation.json'],
         'numbers': {k: {g: v['Delta_N per cycle'][-1] for g, v in d.items()} for k, d in r3.items() if k.startswith('reheating')},
         'caveat': 'the direction of the shift of Delta N under reheating depends on the potential: up for the periodic potential A, down for the non-periodic potential B'},
  'X4': {'builder': 'PARTLY_TRUE', 'verifier': 'PARTLY_TRUE', 'files': ['v0_covariant_derivation.json', 'v4_gr_turnaround.json', 'v4b_screened.json'],
         'caveat': 'the three reported statements can hold together by construction only if the turnaround density is below 2.9e-17 rho_c; shown at 1e-7 and 1e-9 rho_c'},
  'X5': {'builder': 'FALSE', 'verifier': 'NOT_CHECKABLE', 'files': ['v5a_floquet.json', 'v5c_floquet_mid.json', 'v5b_lattice_low.json', 'v5b_lattice_mid.json', 'v5b_lattice_big.json'],
         'numbers': {'v5a summary': fl['summary'], 'v5c summary': flm['summary']},
         'reason': 'by the letter of my first rule (all low-Delta-N backgrounds grow) FALSE is confirmed for backgrounds with 0.1 < Delta N < 1.5; but on backgrounds with Delta N = 4.3 and 8.8 (added after the declared plan) the gradient energy at bounces falls for several cycles and the first/last ratio over 8 cycles exceeds 2000 on one of them, with fragmentation and with the universe still bouncing. The quoted numbers are therefore reproducible in part on an unknown background and cannot be called false; the method critique of the builder is confirmed.'},
  'X6': {'builder': 'NOT_CHECKABLE', 'verifier': 'NOT_CHECKABLE', 'files': ['v6_shear_curvature.json'],
         'caveat': 'the statement that 2 percent curvature removes the plateau is model dependent (persistent only for potential A at contrast 4000; one cycle at contrast 1e3; no effect for potential B). Anisotropic Bianchi IX not rechecked.'},
  'X7': {'builder': 'TRUE', 'verifier': 'TRUE', 'files': ['v7_nvg_numbers.json', 'lit/ (data)'],
         'caveat': 'TRUE covers only the independence from NVG. The number 70 is not literally in 2108.07101 (it gives 60 + N_DE); e^70 and the O(10) contraction are in 1904.08022.'},
  'X8': {'builder': 'PARTLY_TRUE', 'verifier': 'PARTLY_TRUE', 'count': {'closed': 0, 'by construction': 3, 'not closed': 2, 'outside this part': 2, 'not checkable': 1}}},
 'item_ii_long_modes_at_turnaround (limited)': {'file': 'v8_ir_modes.json', 'closed form': v8['closed form at H = 0'],
     'growth factors': {k: {q: m['growth factor exp(E)'] for q, m in v['modes'].items()} for k, v in v8.items() if isinstance(v, dict) and 'modes' in v}},
 'deviations_from_declared_plan': [
  'v2a: the first run of my harness stopped at t = 1e-6 because of an event at the starting point (code error, no parameter changed); fixed by integrating in two legs',
  'screened law: the declared form (attempt 1) violates chidot > 0 in a window, as the monotonic-deficit argument shows; attempt 2 uses F = E - d(E) - E x^4; Et changed to 1e-7 and 1e-9 rho_c; Et = 1e-12 rho_c did not finish; the thin layer needs a limited step (first version merged cycles at Et = 1e-9 rho_c)',
  'Floquet scans (v5a, v5c) and the mid-Delta-N lattice were added after the declared plan; no low-Delta-N background of potential B was found (Delta N outside the window or several reversals of phi)',
  'attractor: a separate phidot perturbation was not done (on the section H = 0 the state is one-dimensional); 40 starts around the circle were used instead',
  'v8 (long modes at the turnaround) was added; it uses the quadratic action of the D group, not rederived here',
  'closed FRW grid extended by 1e-2 and 3e-3; reheating Gamma0 = 30 added; contrast 1e2 gave a 0:1 locking (phi turns back twice per cycle)']}
json.dump(out, open('summary.json', 'w'), indent=1)
print(json.dumps(out['per_claim']['X2']['numbers'], indent=1)[:2500])
