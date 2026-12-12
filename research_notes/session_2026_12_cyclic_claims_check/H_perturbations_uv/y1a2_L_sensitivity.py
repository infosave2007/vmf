#!/usr/bin/env python3
"""Y1a2: how the net e-folds per cycle depend on the plateau width L (s = 1/3). This is a declared adjustment:
the first choice L = 10.6 gave only 2.59 e-folds of expansion per cycle (no real dark-energy phase).
The scan shows how finely L must be set to obtain a given Delta N (a measure of tuning of 'Delta N = 73.4161')."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from ylib import Law, PeriodicWell, rhs, derived

res = []
for L in (10.6, 11.0, 11.4, 11.8, 12.0, 12.2, 12.4, 12.6):
    law, pot = Law(s=1/3), PeriodicWell(L=L)
    # start at a bounce-like state: kinetic dominated expanding just after the bounce is awkward; start in the well flank contracting
    ph0, H0 = -1.3, 0.0
    P0 = law.rho_t - pot.V(ph0)
    y0 = [ph0, np.sqrt(2*P0), 0.0, 0.0]        # exactly a turnaround state: rho = rho_t, H = 0
    evH = lambda t, y, *a: y[2]
    cnt = {'n': 0}
    sol = solve_ivp(rhs, (0, 3e6), y0, args=(law, pot), method='DOP853', rtol=1e-11, atol=1e-20, events=evH, max_step=200.0)
    te, ye = sol.t_events[0], sol.y_events[0]
    ev = [(float(t), float(y[3]), 'b' if derived(law, pot, np.array(y))['Hdot'] > 0 else 't') for t, y in zip(te, ye) if t > 1e-6]
    b = [e for e in ev if e[2] == 'b']
    dN = [b[i+1][1] - b[i][1] for i in range(len(b)-1)]
    per = [b[i+1][0] - b[i][0] for i in range(len(b)-1)]
    res.append({'L': L, 'n_bounces': len(b), 'dN_per_cycle_first5': dN[:5], 'period_first5': per[:5], 'success': bool(sol.success)})
    print(L, len(b), dN[:4], per[:4], flush=True)
dNs = [(r['L'], r['dN_per_cycle_first5'][2]) for r in res if len(r['dN_per_cycle_first5']) > 2]
out = {'scan': res, 'dN_vs_L': dNs}
if len(dNs) >= 2:
    out['d ln(dN)/dL between last two'] = float(np.log(dNs[-1][1]/dNs[-2][1])/(dNs[-1][0] - dNs[-2][0]))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
