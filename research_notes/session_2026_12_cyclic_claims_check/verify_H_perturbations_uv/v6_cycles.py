#!/usr/bin/env python3
"""V_i: multi-cycle background, own law and potential (different from the builder's and from group G).
(1) net e-folds per cycle versus the period L of the potential (plateau width); d ln(dN)/dL.
(2) uncoupled radiation: its density at successive turnarounds and bounces (what happens to ordinary matter).
(3) different integrators (DOP853, Radau, LSODA) for one case: cycle-to-cycle reproducibility of dN.
Constraint error is reported as |3H^2 - f(rho)|/rho (the relative form used in v1b divides by 3H^2 + |f| and is meaningless at H = 0)."""
import json, time
import numpy as np
from scipy.integrate import solve_ivp
from vlib import Law, Pot, start_on_plateau, rhs, derived


def cyc(law, pot, y0, n_turn, method='DOP853', rtol=1e-12, budget=80.0, t_chunk=2e3):
    atol = [1e-13, 1e-18, 1e-18, 1e-12, 1e-40]
    evH = lambda t, y, *a: y[2]
    t = 0.0; y = np.array(y0, float); ev = []; mx = 0.0; minpd = np.inf; min1 = np.inf; t0 = time.time()
    while sum(1 for e in ev if e['kind'] == 'turnaround') < n_turn and time.time() - t0 < budget:
        sol = solve_ivp(rhs, (t, t + t_chunk), y, args=(law, pot), method=method, rtol=rtol, atol=atol, events=evH)
        d = derived(law, pot, sol.y)
        mx = max(mx, float(np.max(np.abs(d['constraint'])/d['rho'])))
        minpd = min(minpd, float(d['phidot'].min())); min1 = min(min1, float((1 - d['fp']).min()))
        for te, ye in zip(sol.t_events[0], sol.y_events[0]):
            dd = {k: float(v) for k, v in derived(law, pot, np.array(ye)).items()}
            dd['t'] = float(te); dd['kind'] = 'turnaround' if dd['Hdot'] < 0 else 'bounce'
            ev.append(dd)
        t = sol.t[-1]; y = sol.y[:, -1]
        if len(sol.t) < 200: t_chunk *= 3
    return ev, dict(max_abs_constraint_over_rho=mx, min_phidot=minpd, min_one_minus_fprime=min1, wall=time.time() - t0, t_end=float(t), N_end=float(y[3]))


out = {'L_scan': [], 'radiation': {}, 'integrators': {}}
for L in [11.0, 11.5, 12.0, 12.2, 12.4, 12.6, 12.8, 13.0, 13.2]:
    law = Law(s=1/3); pot = Pot(L=L)
    ev, info = cyc(law, pot, start_on_plateau(law, pot, -3.0), 5)
    tt = [e for e in ev if e['kind'] == 'turnaround']
    dN = [tt[i+1]['N'] - tt[i]['N'] for i in range(len(tt) - 1)]
    per = [tt[i+1]['t'] - tt[i]['t'] for i in range(len(tt) - 1)]
    out['L_scan'].append(dict(L=L, n_turn=len(tt), dN=dN, period=per, **info))
    print('L=%.1f turns=%d dN=%s period=%s constr=%.1e minpd=%.1e min(1-fp)=%.1e wall=%.0f' % (L, len(tt), np.round(dN, 4), np.round(per[-1:], 0), info['max_abs_constraint_over_rho'], info['min_phidot'], info['min_one_minus_fprime'], info['wall']), flush=True)
Ls = np.array([r['L'] for r in out['L_scan'] if len(r['dN']) >= 2]); dNs = np.array([r['dN'][-1] for r in out['L_scan'] if len(r['dN']) >= 2])
sl = np.diff(np.log(dNs))/np.diff(Ls)
out['dlnDN_dL_local'] = [float(q) for q in sl]
print('d ln dN/dL local:', np.round(sl, 3), ' (c = 4.0)')
# L needed for dN = 73.4 by extrapolation of the last slope (stated as extrapolation), and the window in L for dN in [60, 90]
if len(sl):
    s_ = sl[-1]; L73 = Ls[-1] + np.log(73.4/dNs[-1])/s_
    out['extrapolation'] = {'slope_used': float(s_), 'L_for_73.4': float(L73), 'L_for_60': float(Ls[-1] + np.log(60/dNs[-1])/s_), 'L_for_90': float(Ls[-1] + np.log(90/dNs[-1])/s_),
                            'dL_for_dN_plus_minus_1_at_73.4': float(1/(73.4*s_))}
    print(out['extrapolation'])
# radiation
law = Law(s=1/3); pot = Pot(L=11.5)
y0 = start_on_plateau(law, pot, -3.0, rr0=1e-7)
ev, info = cyc(law, pot, y0, 5)
rows = [{'kind': e['kind'], 't': e['t'], 'N': e['N'], 'rho_total': e['rho'], 'rho_rad': e['rho_r'], 'rho_rad_over_total': e['rho_r']/e['rho']} for e in ev]
out['radiation'] = {'rho_r0': 1e-7, 'events': rows, **info}
for r in rows:
    print('  %-10s N=%8.4f rho=%.3e rho_r=%.3e frac=%.3e' % (r['kind'], r['N'], r['rho_total'], r['rho_rad'], r['rho_rad_over_total']))
tt = [e for e in ev if e['kind'] == 'turnaround']
out['radiation']['ln_ratio_rho_r_successive_turnarounds'] = [float(np.log(tt[i+1]['rho_r']/tt[i]['rho_r'])) for i in range(len(tt) - 1)]
out['radiation']['minus4_dN'] = [float(-4*(tt[i+1]['N'] - tt[i]['N'])) for i in range(len(tt) - 1)]
print(out['radiation']['ln_ratio_rho_r_successive_turnarounds'], out['radiation']['minus4_dN'])
# integrators
for m, rt in (('DOP853', 1e-12), ('Radau', 1e-10), ('LSODA', 1e-11)):
    law = Law(s=1/3); pot = Pot(L=11.5)
    ev, info = cyc(law, pot, start_on_plateau(law, pot, -3.0), 5, method=m, rtol=rt, budget=120)
    tt = [e for e in ev if e['kind'] == 'turnaround']
    out['integrators'][m] = {'rtol': rt, 'dN': [tt[i+1]['N'] - tt[i]['N'] for i in range(len(tt) - 1)], **info}
    print(m, [round(q, 8) for q in out['integrators'][m]['dN']], '%.1e' % info['max_abs_constraint_over_rho'])
json.dump(out, open('v6_cycles.json', 'w'), indent=1)
