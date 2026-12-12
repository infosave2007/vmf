#!/usr/bin/env python3
"""Y1a: cyclic background of my own (parameters from declared.json), several cycles, for s = 1/3, 0.9, 0.99.
Outputs turnaround/bounce times, e-folds per cycle, constraint error, quantities at the turnaround and bounce.
"""
import json
import sys
import numpy as np
from scipy.integrate import solve_ivp
from ylib import Law, PeriodicWell, rhs, derived


def run(s, L=10.6, x0=-2.9, t_max=4e5, n_events=9, rtol=1e-12, atol=1e-20):
    law = Law(s=s)
    pot = PeriodicWell(L=L)
    ph0 = x0
    # slow-roll start on the plateau: solve 3H^2 = f(P + V), phidot = -V'/(3H) by iteration
    pd = 0.0
    for _ in range(200):
        H = np.sqrt(law.f(0.5*pd*pd + pot.V(ph0))/3)
        pd = -pot.Vp(ph0)/(3*H)
    y0 = [ph0, pd, H, 0.0]
    evH = lambda t, y, *a: y[2]
    evH.terminal = False
    sol = solve_ivp(rhs, (0, t_max), y0, args=(law, pot), method='DOP853', rtol=rtol, atol=atol, events=evH,
                    dense_output=True, max_step=50.0)
    return law, pot, sol


def analyse(s, **kw):
    law, pot, sol = run(s, **kw)
    te = sol.t_events[0]
    ye = sol.y_events[0]
    d_all = derived(law, pot, sol.y)
    out = {'s': s, 'success': bool(sol.success), 't_end': float(sol.t[-1]), 'nsteps': int(len(sol.t)),
           'max_abs_constraint': float(np.max(np.abs(d_all['constraint']))),
           'max_rel_constraint_3H2': float(np.max(np.abs(d_all['constraint'])/(np.abs(law.f(d_all['rho'])) + 3*d_all['H']**2 + 1e-300))),
           'min_phidot': float(d_all['phidot'].min()), 'min_delta_over_P': float((d_all['delta']/d_all['P']).min()),
           'events': []}
    for t, y in zip(te, ye):
        d = derived(law, pot, np.array(y))
        kind = 'turnaround' if d['Hdot'] < 0 else 'bounce'
        out['events'].append({'kind': kind, 't': float(t), 'N': float(d['N']), 'phi': float(d['phi']), 'x_in_period': float(pot.x(d['phi'])),
                              'rho': float(d['rho']), 'P': float(d['P']), 'V': float(d['V']), 'Hdot': float(d['Hdot']),
                              'r=Hdot/P': float(d['Hdot']/d['P']), 'delta/P': float(d['delta']/d['P']),
                              'cs2_IR_H0': float(-1/3 + 2*d['Hdot']/(3*d['P'])), 'cs2_UV_H0': float(1 + 2*d['Hdot']/d['P'])})
    tb = [e for e in out['events'] if e['kind'] == 'bounce']
    tt = [e for e in out['events'] if e['kind'] == 'turnaround']
    out['dN_bounce_to_bounce'] = [tb[i+1]['N'] - tb[i]['N'] for i in range(len(tb)-1)]
    out['dN_turn_to_turn'] = [tt[i+1]['N'] - tt[i]['N'] for i in range(len(tt)-1)]
    out['period_bounce_to_bounce'] = [tb[i+1]['t'] - tb[i]['t'] for i in range(len(tb)-1)]
    # expansion and contraction e-folds per cycle
    seq = out['events']
    out['dN_segments'] = [{'from': seq[i]['kind'], 'to': seq[i+1]['kind'], 'dN': seq[i+1]['N'] - seq[i]['N'], 'dt': seq[i+1]['t'] - seq[i]['t']} for i in range(len(seq)-1)]
    return out


if __name__ == '__main__':
    res = {}
    for s in (1/3, 0.9, 0.99):
        r = analyse(s)
        res['s=%.4g' % s] = r
        print('s', s, 'ok', r['success'], 'constraint', r['max_abs_constraint'], 'min phidot', r['min_phidot'])
        for e in r['events'][:8]:
            print('  ', e['kind'], 't=%.5g N=%.5f x=%.4f rho=%.4g P=%.4g r=%.4f cs2IR=%.4f cs2UV=%.4f' % (e['t'], e['N'], e['x_in_period'], e['rho'], e['P'], e['r=Hdot/P'], e['cs2_IR_H0'], e['cs2_UV_H0']))
        print('  dN b-b', r['dN_bounce_to_bounce'], 'dN t-t', r['dN_turn_to_turn'])
    json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
