#!/usr/bin/env python3
"""P2: attractor test and knob scans around the declared first attempt (V_DE = 1e-112 rho_c).
Every scan changes ONE input; the last complete cycle of a 4-bounce run is reported."""
import json, time, sys, math
import numpy as np
from hotlib import Pot, Hot, T_of_rho
KEYS = ('Delta_N', 'u_b_next', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV(E_b=3.2e16)', 'n_turnarounds', 'u_turn', 'u_at_mde',
        'bounce_err_next', 'turn_err', 'rho_r_b_next', 'V_at_mde', 'N_today_to_turn', 'T_today_GeV(g=3.363)', 'Delta_phi/P')

def last(pot_kw=None, c_r=1e-6, c_m=None, u0=1.5, rr0=0.0, rm0=0.0, nb=4, rtol=1e-10, law=None, full=False, max_step=0.25):
    pot = Pot(**(pot_kw or {}))
    if c_m is None:
        c_m = 1e-24*c_r
    m = Hot(pot, law=law, c_r=c_r, c_m=c_m, rtol=rtol, max_step=max_step)
    try:
        res = m.run(m.bounce_state(u0, rr0, rm0), n_bounces=nb, tau_max=3000, max_steps=150000)
    except Exception as ex:
        return {'error': repr(ex)}
    cyc = res['cycles']
    o = {'status': res['status'], 'cycles_completed': len(cyc), 'peak': res['peak'], 'resid_i': res['max_constraint_residual_in_integrated_windows']}
    if cyc:
        o.update({k: cyc[-1].get(k) for k in KEYS})
        o['Delta_N_all'] = [c['Delta_N'] for c in cyc]
        o['u_b_all'] = [c['u_b_next'] for c in cyc]
        if len(cyc) > 1:
            o['|Delta_N last - previous|'] = abs(cyc[-1]['Delta_N'] - cyc[-2]['Delta_N'])
    else:
        o['final'] = res['final']; o['events'] = [(e[0], e[2]) for e in res['events']][:12]
    if full:
        o['all_cycles'] = cyc
    return o

if __name__ == '__main__':
    out = {}; t00 = time.time()
    def save():
        out['wall_s'] = time.time() - t00
        json.dump(out, open('p2b_scans.json', 'w'), indent=1, default=float)

    # 0. numerical convergence of the reference cycle
    out['convergence'] = {('rtol=%g,max_step=%g' % (rt, ms)): last(rtol=rt, max_step=ms) for rt, ms in ((1e-8, 0.25), (1e-10, 0.25), (1e-12, 0.25), (1e-10, 0.05))}
    ref = out['convergence']['rtol=1e-10,max_step=0.25']
    print('ref', {k: ref[k] for k in ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq')}); sys.stdout.flush(); save()

    # 1. attractor: different starting points and backgrounds
    att = {}
    for u0 in (0.3, 1.1, 1.5, 1.7728, 2.1728, 2.5728, 4.0, 8.0, 15.0, 25.0, 30.0, 40.0, 55.0):
        att['u0=%g' % u0] = last(u0=u0, nb=5)
    for rr0 in (1e-4, 1e-2, 0.5):
        att['u0=1.5, rho_r0=%g' % rr0] = last(rr0=rr0, nb=5)
    att['u0=1.5, rho_m0=1e-3'] = last(rm0=1e-3, nb=5)
    out['attractor'] = att
    conv = [v for v in att.values() if v.get('cycles_completed', 0) >= 2]
    out['attractor_summary'] = {'starts': len(att), 'converged to the same Delta_N within 1e-6': int(sum(1 for v in conv if abs(v['Delta_N'] - ref['Delta_N']) < 1e-6)),
                                'spread of Delta_N (last cycle)': float(np.ptp([v['Delta_N'] for v in conv])) if conv else None,
                                'spread of u_b': float(np.ptp([v['u_b_next'] for v in conv])) if conv else None,
                                'first-cycle Delta_N by start': {k: (v['Delta_N_all'][0] if v.get('Delta_N_all') else None) for k, v in att.items()}}
    print('attractor', out['attractor_summary']); sys.stdout.flush(); save()

    # 2. radiation coupling over 12 orders, ratio c_m/c_r fixed
    sc = {}
    for lg in np.arange(-11, 1.01, 0.5):
        sc['c_r=1e%+.1f' % lg] = last(c_r=10**lg)
    out['scan_c_r (c_m = 1e-24 c_r)'] = sc; save()
    for co in (20.0, 80.0):
        sc2 = {}
        for lg in np.arange(-8, 1.01, 0.5):
            sc2['c_r=1e%+.1f' % lg] = last(pot_kw={'c_out': co}, c_r=10**lg)
        out['scan_c_r, c_out=%g' % co] = sc2; save()
    print('c_r scan done', time.time() - t00); sys.stdout.flush()

    # 3. matter coupling at fixed c_r
    out['scan_c_m (c_r = 1e-6)'] = {('c_m=1e%+.1f' % lg): last(c_m=10**lg) for lg in np.arange(-33, -26.9, 1.0)}
    # 4. plateau slope, period, height, reference point
    out['scan_lam'] = {('lam=%g' % l): last(pot_kw={'lam': l}) for l in (0.2, 0.3, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2, 1.4)}
    out['scan_P'] = {('P=%g' % p): last(pot_kw={'P': p}) for p in (46.0, 50.0, 55.0, 60.0, 65.0, 70.0, 80.0)}
    out['scan_V_DE'] = {('V_DE=%g' % v): last(pot_kw={'V_DE': v}) for v in (1e-40, 1e-60, 1e-90, 1e-110, 1e-112, 2.4e-113, 1e-114)}
    out['scan_u_ref'] = {('u_ref=%g' % u): last(pot_kw={'u_ref': u}) for u in (14.0, 16.0, 18.0, 20.0, 22.0)}
    save()
    # 5. well shape
    out['scan_V0'] = {('V0=%g' % v): last(pot_kw={'V0': v}) for v in (0.01, 0.03, 0.1, 0.3, 0.9)}
    out['scan_c_in'] = {('c_in=%g' % c): last(pot_kw={'c_in': c}) for c in (6.0, 8.0, 10.0, 15.0, 25.0)}
    out['scan_c_out'] = {('c_out=%g' % c): last(pot_kw={'c_out': c}) for c in (15.0, 20.0, 40.0, 80.0)}
    out['scan_r_sawtooth'] = {('r=%g' % r): last(pot_kw={'r': r}) for r in (0.8, 0.9, 0.98)}
    save()
    print('all scans done', time.time() - t00)
