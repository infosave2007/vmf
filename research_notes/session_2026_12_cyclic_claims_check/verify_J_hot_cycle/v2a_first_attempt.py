#!/usr/bin/env python3
"""P2 first attempt exactly as declared (no adjustment)."""
import json, time, math
from vhot import Pot, Hot, brief
t0 = time.time()
pot = Pot()                      # declared: V_DE 1e-112, V0 0.3, c_in 8, c_out 30, P 75, lam 1, u_ref 20
m = Hot(pot, c_r=1e-5, c_m=1e-29)
res = m.run(u_b=1.0, n_bounces=5)
out = dict(params=pot.params(), c_r=m.c_r, c_m=m.c_m, status=res['status'], chunks=res['chunks'], nfev=res['nfev'], max_constraint_residual_T=res['max_constraint_residual_T'],
           peak=res['peak'], cycles=res['cycles'], seconds=time.time() - t0)
json.dump(out, open('v2a_first_attempt.json', 'w'), indent=1, default=float)
print(res['status'], res['chunks'], res['nfev'], 'sec', time.time() - t0, 'maxres', res['max_constraint_residual_T'], res['peak'])
for r in res['cycles']:
    print(brief(r))
