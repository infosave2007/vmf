#!/usr/bin/env python3
"""P2: orbits above the upper threshold in c_r (declared potential). Six bounces, every cycle listed."""
import json
from hotlib import Pot, Hot
out = {}
for c in (10**-1.5, 0.1, 10**-0.5, 1.0):
    m = Hot(Pot(), c_r=c, c_m=1e-24*c, rtol=1e-10)
    r = m.run(m.bounce_state(1.5), n_bounces=7)
    out['c_r=%.4g' % c] = [{k: cy.get(k) for k in ('Delta_N', 'Delta_phi/P', 'u_b', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'u_turn', 'T_reh_GeV(E_b=3.2e16)')} for cy in r['cycles']]
json.dump(out, open('p2e_above_threshold.json', 'w'), indent=1, default=float)
for k, v in out.items():
    print(k)
    for cy in v: print('   ', {a: (round(b, 3) if isinstance(b, float) else b) for a, b in cy.items()})
