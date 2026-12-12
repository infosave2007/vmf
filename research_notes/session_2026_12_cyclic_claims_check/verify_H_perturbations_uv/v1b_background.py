#!/usr/bin/env python3
"""V1b / V_i: own cyclic background. Scan of plateau period L. Net e-folds per cycle, constraint, signs."""
import json, sys
import numpy as np
from vlib import Law, Pot, start_on_plateau, run_bg, events, derived

res = {}
for L in [8.0, 9.0, 10.0, 11.0, 12.0]:
    law = Law(s=1/3); pot = Pot(L=L)
    y0 = start_on_plateau(law, pot, -0.45*L)
    sol = run_bg(law, pot, y0, 3e6, dense=False)
    ev = events(law, pot, sol)
    d = derived(law, pot, sol.y)
    tb = [e for e in ev if e['kind'] == 'bounce']; tt = [e for e in ev if e['kind'] == 'turnaround']
    r = {'L': L, 'success': bool(sol.success), 'status': int(sol.status), 't_end': float(sol.t[-1]), 'n_bounce': len(tb), 'n_turn': len(tt),
         'max_abs_constraint': float(np.max(np.abs(d['constraint']))), 'min_phidot': float(d['phidot'].min()), 'min_one_minus_fp': float((1 - d['fp']).min()),
         'dN_turn_to_turn': [tt[i+1]['N'] - tt[i]['N'] for i in range(len(tt) - 1)],
         'dN_bounce_to_bounce': [tb[i+1]['N'] - tb[i]['N'] for i in range(len(tb) - 1)],
         'turn_P': [e['P'] for e in tt], 'turn_x': [float(pot._x(e['phi'])) for e in tt], 'bounce_rho': [e['rho'] for e in tb],
         'N_end': float(sol.y[3, -1]), 'phi_end': float(sol.y[0, -1])}
    res['L=%g' % L] = r
    print(L, r['success'], r['n_bounce'], r['n_turn'], 'dN', r['dN_turn_to_turn'][:4], 'constr %.2e' % r['max_abs_constraint'], 'minpd %.3e' % r['min_phidot'], 'PT', r['turn_P'][:3], 'Nend %.2f tend %.3g' % (r['N_end'], r['t_end']))
json.dump(res, open('v1b_background.json', 'w'), indent=1)
