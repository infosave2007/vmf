#!/usr/bin/env python3
"""V1b / V_i: own cyclic background. Scan of the period L of the potential: net e-folds per cycle on the attractor,
constraint, signs. First version of this script (start at x0 = -0.45 L, t_max = 3e6, no cycle limit) did not finish in 600 s
and was killed: with large L the field sits on the plateau for a very long time. This version stops after n_cyc turnarounds
or when the wall-clock budget is exceeded, and starts at x0 = -3.0."""
import json, time
import numpy as np
from scipy.integrate import solve_ivp
from vlib import Law, Pot, start_on_plateau, rhs, derived


def cycles(law, pot, y0, n_turn=5, t_chunk=2e3, budget=40.0, rtol=1e-12):
    atol = [1e-13, 1e-18, 1e-18, 1e-12, 1e-30]
    evH = lambda t, y, *a: y[2]
    t = 0.0; y = np.array(y0, float); ev = []; mx = 0.0; minpd = np.inf; min1fp = np.inf
    t0 = time.time()
    while sum(1 for e in ev if e['kind'] == 'turnaround') < n_turn and time.time() - t0 < budget:
        sol = solve_ivp(rhs, (t, t + t_chunk), y, args=(law, pot), method='DOP853', rtol=rtol, atol=atol, events=evH)
        d = derived(law, pot, sol.y)
        mx = max(mx, float(np.max(np.abs(d['constraint'])/(3*d['H']**2 + np.abs(law.f(d['rho'])) + 1e-300))))
        minpd = min(minpd, float(d['phidot'].min())); min1fp = min(min1fp, float((1 - d['fp']).min()))
        for te, ye in zip(sol.t_events[0], sol.y_events[0]):
            dd = {k: float(v) for k, v in derived(law, pot, np.array(ye)).items()}
            dd['t'] = float(te); dd['kind'] = 'turnaround' if dd['Hdot'] < 0 else 'bounce'; dd['x'] = float(pot._x(dd['phi']))
            ev.append(dd)
        t = sol.t[-1]; y = sol.y[:, -1]
        if y[3] > 400: t_chunk = 1e5
    return ev, dict(max_rel_constraint=mx, min_phidot=minpd, min_one_minus_fp=min1fp, t_end=float(t), N_end=float(y[3]), wall=time.time() - t0)


if __name__ == '__main__':
    res = {}
    for L in [9.0, 10.0, 10.5, 10.8, 11.0, 11.1, 11.2, 11.3, 11.4, 11.5, 11.6, 11.8, 12.0]:
        law = Law(s=1/3); pot = Pot(L=L)
        ev, info = cycles(law, pot, start_on_plateau(law, pot, -3.0))
        tt = [e for e in ev if e['kind'] == 'turnaround']; tb = [e for e in ev if e['kind'] == 'bounce']
        r = dict(L=L, n_turn=len(tt), n_bounce=len(tb), dN_turn_to_turn=[tt[i+1]['N'] - tt[i]['N'] for i in range(len(tt)-1)],
                 period=[tt[i+1]['t'] - tt[i]['t'] for i in range(len(tt)-1)], P_T=[e['P'] for e in tt], x_T=[e['x'] for e in tt],
                 rho_bounce=[e['rho'] for e in tb], **info)
        res['L=%g' % L] = r
        print('L=%5.2f turns=%d dN=%s constr=%.1e minpd=%.2e min(1-fp)=%.2e wall=%.0fs' % (L, len(tt), np.round(r['dN_turn_to_turn'], 4), info['max_rel_constraint'], info['min_phidot'], info['min_one_minus_fp'], info['wall']), flush=True)
    json.dump(res, open('v1b_background.json', 'w'), indent=1)
