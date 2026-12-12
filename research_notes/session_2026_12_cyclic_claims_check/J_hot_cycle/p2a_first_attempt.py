#!/usr/bin/env python3
"""P2, first attempt exactly as declared (no adjustment). Cheap code test at V_DE = 1e-60 first, then 1e-112."""
import json, time, sys
import numpy as np
from hotlib import Pot, Hot
out = {}
for VDE in (1e-60, 1e-112):
    P = 60.0 if VDE == 1e-112 else 60.0
    pot = Pot(V_DE=VDE)
    m = Hot(pot, c_r=1e-6, c_m=1e-30)
    t0 = time.time()
    res = m.run(m.bounce_state(1.5), n_bounces=4, tau_max=6000)
    o = {'params': pot.params(), 'c_r': m.c_r, 'c_m': m.c_m, 'status': res['status'], 'steps': res['steps'], 'wall_s': time.time() - t0,
         'max_constraint_residual_in_integrated_windows': res['max_constraint_residual_in_integrated_windows'], 'peak': res['peak'],
         'cycles': res['cycles'], 'event_names': [e[0] for e in res['events']][:60], 'final': res['final']}
    out['V_DE=%g' % VDE] = o
    print(json.dumps(o, indent=1, default=float)[:6000]); sys.stdout.flush()
    json.dump(out, open('p2a_first_attempt.json', 'w'), indent=1, default=float)
