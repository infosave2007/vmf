#!/usr/bin/env python3
"""V9: summary of the verification and list of deviations from declared.json (written after all runs)."""
import json
out = {
 'verdict': 'CONFIRMED_WITH_CAVEAT',
 'per_claim': {
  'D1': ['TRUE', 'TRUE', 'covariant Einstein + field equations (FLRW and Bianchi I), residuals 0: v1_covariant_background.json'],
  'D2': ['TRUE', 'TRUE', 'ceiling r/e, single valued H^2(rho), no GR limit: v2_gaussian.json'],
  'D3': ['PARTLY_TRUE (task K part FALSE)', 'PARTLY_TRUE (task K part FALSE)', 'own bounce in chi variable, builder numbers reproduced, arithmetic reproduced: v3, v3b, v5d'],
  'D4': ['PARTLY_TRUE', 'PARTLY_TRUE', 'no failure for any shear fraction, also for data set in contraction: v4_shear.json, v8'],
  'D5': ['PARTLY_TRUE (window number NOT_CHECKABLE)', 'PARTLY_TRUE (window number NOT_CHECKABLE)', 'Newtonian gauge derivation gives the same zeta equation (residual 0); IR growth reproduced: v5a, v5b, v5c, v5d'],
  'D6': ['FALSE', 'FALSE', 'single bounce, a ~ t^0.174, periodic demo Delta N = 0: v6_cycle.json'],
  'D7': ['PARTLY_TRUE', 'PARTLY_TRUE', 'repo references verified, repo function bounce reproduced in another clock: v7_repo_function.json'],
  'D8': ['PARTLY_TRUE', 'classification confirmed; the label is softer than the evidence (claim as worded is FALSE)', 'own rule'],
 },
 'deviations_from_declaration': [
  'v4 part (b): shear data set in the contracting phase added (declared scan was at the bounce only)',
  'v5c part (ii) and v5d: runs with the builder parameters added to test whether the builder numbers were really computed',
  'v5e: tensor equation and the tower law as a constraint field added',
  'v8: inferred reported set long modes, repo function with shear, analytic free scalar control added',
  'long run: clock range reduced from 8 chi0 to 6 chi0 (free scalar overflow at 8 chi0; t at 6 chi0 is 1.1e7, far beyond 1e4)',
  'potential V: exponent arguments clipped at 150 to avoid overflow (changes |V| only below 1e-65); v3 and v5b were rerun, results identical',
  'LSODA with rtol 1e-12 agrees with fixed step RK4 only to 3e-8 (absolute) at chi = -3; Radau and LSODA differ by 0.16 in t at t = 5.5e4 (relative 3e-6). Conclusions do not depend on this.',
  'v5c_longrun_partial_own_well.json is the output of a first run that was stopped (free scalar stuck at 8 chi0); kept for the record',
  'some of my files were added to git by an external process; I made no commits',
 ],
 'errors_or_caveats_found_in_builder': [
  'D8 label PARTLY_TRUE is softer than the evidence: with (a) yes, (b) no, (c) no and one bounce, the claim as the builder worded it is FALSE',
  'key finding 1 says all quoted numbers fit one parameter set: Hdot_b, denominator and ceiling fit; U0 and chi0 separately need V = 0 at the bounce; the quoted duration 3.800 differs from 3.868 by 1.8 percent; 0.429 e-folds and w maxima are not tested by this set',
  'D7: the repo has two different modified Friedmann laws (LQC type in the cuscuton sector, Hayward tower in task K); the builder gives both H_max values but does not say that the tower law has no flat bounce',
  'the phrase only 3.3 over |t| <= 80 refers to k = 0.03, free scalar; shorter modes show max|zeta| of 13 to 30 in the same window (oscillating, not unstable)',
 ],
}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, ensure_ascii=False)
print('written')
