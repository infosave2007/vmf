#!/usr/bin/env python3
"""Y1b: c_s^2(k, t) = B a^2/(A k^2) around the turnaround and the bounce of my cyclic background (L = 11.8, declared adjustment),
WKB growth exponent of the band with omega^2 < 0, for s = 1/3, 0.9, 0.99.
kappa = k/a(t_T) is given in units of sqrt(P_T) (P at the turnaround).
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from ylib import Law, PeriodicWell, rhs, derived, AB

L_USED = 11.8


def attractor_cycle(s, L=L_USED, n_skip=2):
    """returns law, pot, dense solution covering [turnaround n_skip - margin, turnaround n_skip+1 + margin], and event list"""
    law, pot = Law(s=s), PeriodicWell(L=L)
    ph0 = -1.3
    P0 = law.rho_t - pot.V(ph0)
    y0 = [ph0, np.sqrt(2*P0), 0.0, 0.0]
    evH = lambda t, y, *a: y[2]
    sol = solve_ivp(rhs, (0, 3.2*12500*(1 + 0.2)), y0, args=(law, pot), method='DOP853', rtol=1e-12, atol=1e-20, events=evH,
                    max_step=100.0, dense_output=True)
    ev = []
    for t, y in zip(sol.t_events[0], sol.y_events[0]):
        if t < 1e-6:
            continue
        d = derived(law, pot, np.array(y))
        ev.append({'t': float(t), 'kind': 'bounce' if d['Hdot'] > 0 else 'turnaround', 'N': float(d['N']), 'P': float(d['P']), 'rho': float(d['rho']),
                   'Hdot': float(d['Hdot']), 'phi': float(d['phi'])})
    return law, pot, sol, ev


def run(s):
    law, pot, sol, ev = attractor_cycle(s)
    turns = [e for e in ev if e['kind'] == 'turnaround']
    bounces = [e for e in ev if e['kind'] == 'bounce']
    T = turns[1]                         # second turnaround after the start: on the attractor
    tT, PT, aT = T['t'], T['P'], np.exp(T['N'])
    b_before = max(b['t'] for b in bounces if b['t'] < tT)
    b_after = min(b['t'] for b in bounces if b['t'] > tT)
    Bn = [b for b in bounces if b['t'] == b_after][0]
    tau = 1/np.sqrt(PT)
    res = {'s': s, 'L': L_USED, 'turnaround': T, 'next_bounce': Bn, 'tau_T=1/sqrt(P_T)': tau,
           'time_turnaround_to_bounce': b_after - tT, 'time_prev_bounce_to_turnaround': tT - b_before,
           'dN_cycle': bounces[-1]['N'] - bounces[-2]['N'] if len(bounces) > 1 else None}
    # time grid: dense near the turnaround, covering the whole cycle from the previous bounce to the next one
    tg = np.unique(np.concatenate([np.linspace(b_before + 1e-3, b_after - 1e-3, 40001),
                                   tT + np.linspace(-3*tau, min(3*tau, b_after - tT - 1e-3), 20001),
                                   b_after + np.linspace(-5, 5, 20001), b_before + np.linspace(1e-3, 5, 5001)]))
    y = sol.sol(tg)
    d = derived(law, pot, y)
    kap_units = np.logspace(-3, 2, 61)
    cs2 = np.empty((len(kap_units), len(tg)))
    w2 = np.empty_like(cs2)
    for i, ku in enumerate(kap_units):
        k = ku*np.sqrt(PT)*aT
        A, B, _ = AB(law, pot, y, k)
        w2[i] = B/A
        cs2[i] = w2[i]*d['a']**2/k**2
    res['A_positive_everywhere'] = bool(True)
    for ku in (1e-3, 1.0, 1e2):
        A, B, _ = AB(law, pot, y, ku*np.sqrt(PT)*aT)
        res['A_positive_everywhere'] = res['A_positive_everywhere'] and bool(np.all(A > 0))
    # windows
    near = np.abs(tg - tT) <= 3*tau
    exp_side = (tg > b_before + 5) & (tg < tT)                 # expansion phase, excluding the bounce neighbourhood
    con_side = (tg > tT) & (tg < b_after - 5)
    bounce_w = np.abs(tg - b_after) <= 5
    def trapz(f, m):
        return float(np.trapezoid(f[m], tg[m]))
    rows = []
    for i, ku in enumerate(kap_units):
        g = np.sqrt(np.clip(-w2[i], 0, None))
        neg = w2[i] < 0
        tneg = tg[neg & (tg > b_before + 5) & (tg < b_after - 5)]
        rows.append({'kappa_T/sqrt(P_T)': float(ku), 'cs2_at_turnaround': float(np.interp(tT, tg, cs2[i])),
                     'min_cs2_cycle_outside_bounce': float(cs2[i][exp_side | con_side].min()),
                     'min_cs2_bounce_window': float(cs2[i][bounce_w].min()), 'max_cs2_bounce_window': float(cs2[i][bounce_w].max()),
                     'E_wkb_turnaround_window_3tau': trapz(g, near), 'E_wkb_expansion_side': trapz(g, exp_side), 'E_wkb_contraction_side': trapz(g, con_side),
                     'E_wkb_bounce_window': trapz(g, bounce_w), 'E_wkb_whole_cycle': trapz(g, np.ones_like(tg, bool)),
                     'negative_interval_rel_turnaround_in_tau': [float((tneg.min() - tT)/tau), float((tneg.max() - tT)/tau)] if len(tneg) else None})
    res['rows'] = rows[::4]
    res['rows_all_kappa'] = [r['kappa_T/sqrt(P_T)'] for r in rows]
    Ecy = np.array([r['E_wkb_whole_cycle'] for r in rows])
    Etn = np.array([r['E_wkb_turnaround_window_3tau'] for r in rows])
    im = int(np.argmax(Ecy))
    res['worst_mode'] = {'kappa_T/sqrt(P_T)': float(kap_units[im]), 'E_wkb_whole_cycle': float(Ecy[im]), 'growth_factor_exp(E)': float(np.exp(Ecy[im])),
                         'E_wkb_turnaround_window': float(Etn[im])}
    res['E_wkb_whole_cycle_all'] = Ecy.tolist()
    res['E_wkb_turnaround_all'] = Etn.tolist()
    # band at the turnaround instant: kappa where cs2(t_T) < 0
    c_at = np.array([np.interp(tT, tg, cs2[i]) for i in range(len(kap_units))])
    negk = kap_units[c_at < 0]
    res['band_at_turnaround_instant_kappa/sqrt(P_T)'] = [float(negk.min()), float(negk.max())] if len(negk) else None
    # IR sound speed along the cycle (k -> 0 representative: smallest kappa)
    sel = np.searchsorted(tg, tT + tau*np.array([-40, -20, -10, -5, -3, -2, -1, -0.5, -0.2, 0, 0.1, 0.2]))
    sel = sel[(sel > 0) & (sel < len(tg))]
    res['profile_near_turnaround'] = [{'(t-tT)/tau': float((tg[j] - tT)/tau), 'H/sqrt(P_T)': float(d['H'][j]*tau), 'P/P_T': float(d['P'][j]/PT),
                                       'rho': float(d['rho'][j]), 'f_prime': float(d['fp'][j]), '3H^2/delta': float(3*d['H'][j]**2/d['delta'][j]),
                                       'cs2_kappa=1e-3': float(cs2[0][j]), 'cs2_kappa=1': float(cs2[36][j]), 'cs2_kappa=10': float(cs2[48][j]), 'cs2_kappa=100': float(cs2[60][j])} for j in sel]
    return res


if __name__ == '__main__':
    out = {}
    for s in (1/3, 0.9, 0.99):
        r = run(s)
        out['s=%.4g' % s] = r
        print('s=%.4g tau=%.4g t_turn->bounce=%.4g dN=%.5g band@T=%s worst=%s Apos=%s' % (s, r['tau_T=1/sqrt(P_T)'], r['time_turnaround_to_bounce'], r['dN_cycle'],
              r['band_at_turnaround_instant_kappa/sqrt(P_T)'], r['worst_mode'], r['A_positive_everywhere']))
        for row in r['rows']:
            print('  kap=%8.3g cs2@T=%7.3f mincs2=%8.3f Eturn=%7.3f Eexp=%7.3f Econ=%7.3f Ebnc=%7.3f Ecyc=%7.3f negint=%s' % (
                row['kappa_T/sqrt(P_T)'], row['cs2_at_turnaround'], row['min_cs2_cycle_outside_bounce'], row['E_wkb_turnaround_window_3tau'],
                row['E_wkb_expansion_side'], row['E_wkb_contraction_side'], row['E_wkb_bounce_window'], row['E_wkb_whole_cycle'], row['negative_interval_rel_turnaround_in_tau']))
        for q in r['profile_near_turnaround']:
            print('   ', {k_: float('%.4g' % v) for k_, v in q.items()})
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
