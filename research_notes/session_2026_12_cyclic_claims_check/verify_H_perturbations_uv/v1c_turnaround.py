#!/usr/bin/env python3
"""V1c: modes through a TURNAROUND in Newtonian-gauge variables (Psi, delta phi), own backgrounds, stress variants.
For each background: attractor cycle (third turnaround), window where 3H^2 < 30 (1 - f') P around H = 0 (declared rule),
k grid kappa_T tau in 1e-3..1e2 (tau = 1/sqrt(P_T)).
Outputs per k:
  frozen      = zeta_out/zeta_in for initial data (zeta, zetadot) = (1, 0)
  max_frozen  = max over the window of |zeta(t)| for the same data
  from_zdot   = zeta_out for initial data (0, 1/tau)
  max_Psi, max_F: maxima of the Newtonian potential and of delta phi sqrt(P_T)... (regularity through H = 0)
  E_wkb       = integral over the window of sqrt(max(-omega^2, 0)) dt with omega^2 = B/A (formula verified in v1_covariant.py)
Control: the GR law 3H^2 = rho - rho_t with the same potential (turnaround with f' = 1).
"""
import json, os, sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from vlib import Law, GRLaw, Pot, start_on_plateau, rhs, derived, pert_rhs, zeta_and_dot, PsF_from_zeta
from v1b_background import cycles

HERE = os.path.dirname(os.path.abspath(__file__))
_bj = json.load(open(os.path.join(HERE, '..', 'H_perturbations_uv', 'y2_action_hl.json')))
_s = sp.symbols('a k H H1 H2 p p1')
_cs2 = sp.lambdify(_s, sp.sympify(_bj['cs2_general'], locals={str(q): q for q in _s}), 'numpy')   # equality with my own derivation proven in v1_covariant.py


def omega2(law, pot, y, k):
    d = derived(law, pot, y)
    P = d['P']; rhod = -6*d['H']*P
    H2 = -law.fpp(d['rho'])*rhod*P - d['fp']*d['phidot']*d['phiddot']
    return _cs2(d['a'], k, d['H'], d['Hdot'], H2, d['phidot'], d['phiddot'])*k*k/d['a']**2


def attractor_turn(law, pot, n=3):
    ev, info = cycles(law, pot, start_on_plateau(law, pot, -3.0), n_turn=n + 1, budget=60)
    tt = [e for e in ev if e['kind'] == 'turnaround']; tb = [e for e in ev if e['kind'] == 'bounce']
    return tt, tb, ev


def dense_segment(law, pot, e_start, t_end):
    y0 = [e_start['phi'], e_start['phidot'], e_start['H'], e_start['N'], 0.0]
    return solve_ivp(rhs, (e_start['t'], t_end), y0, args=(law, pot), method='DOP853', rtol=1e-12, atol=[1e-13, 1e-18, 1e-18, 1e-12, 1e-30], dense_output=True)


def study(law, pot, kap_units, label, ratio=30.0, fixed_window=None):
    if isinstance(law, GRLaw):
        # GR control has no bounce: single pass from the plateau through the turnaround
        y0 = start_on_plateau(law, pot, -3.0)
        evH = lambda t, y, *a: y[2]; evH.terminal = True
        s0 = solve_ivp(rhs, (0, 1e6), y0, args=(law, pot), method='DOP853', rtol=1e-12, atol=[1e-13, 1e-18, 1e-18, 1e-12, 1e-30], events=evH, dense_output=True)
        tT = s0.t_events[0][0]; yT = s0.y_events[0][0]
        s1 = solve_ivp(rhs, (tT, tT + 0.5*(tT)), yT, args=(law, pot), method='DOP853', rtol=1e-12, atol=[1e-13, 1e-18, 1e-18, 1e-12, 1e-30], dense_output=True)
        bg = lambda t: np.where(t <= tT, s0.sol(np.minimum(t, tT)), s1.sol(np.maximum(t, tT))) if np.ndim(t) == 0 else None
        def bg(t):
            return s0.sol(t) if t <= tT else s1.sol(t)
        dT = derived(law, pot, yT); tlo, thi = 0.0, s1.t[-1]
    else:
        tt, tb, ev = attractor_turn(law, pot)
        T = tt[2]
        prev_b = max(b['t'] for b in tb if b['t'] < T['t']); next_b = min(b['t'] for b in tb if b['t'] > T['t'])
        eb = [b for b in tb if b['t'] == prev_b][0]
        seg = dense_segment(law, pot, eb, next_b)
        bg = seg.sol; tT = T['t']; dT = derived(law, pot, bg(tT)); tlo, thi = prev_b, next_b
    PT = dT['P']; tau = 1/np.sqrt(PT); aT = dT['a']
    # window by the declared rule
    def R(t):
        d = derived(law, pot, bg(t))
        return 3*d['H']**2/max((1 - d['fp'])*d['P'], 1e-300)
    if fixed_window is None:
        g1 = tT - np.geomspace(1e-3*tau, max(tT - tlo, 1e-2*tau)*0.98, 4000)
        g2 = tT + np.geomspace(1e-3*tau, max(thi - tT, 1e-2*tau)*0.98, 4000)
        r1 = np.array([R(t) for t in g1]); r2 = np.array([R(t) for t in g2])
        i1 = np.argmax(r1 >= ratio) if np.any(r1 >= ratio) else len(g1) - 1
        i2 = np.argmax(r2 >= ratio) if np.any(r2 >= ratio) else len(g2) - 1
        t1, t2 = g1[i1], g2[i2]
        reached = [bool(np.any(r1 >= ratio)), bool(np.any(r2 >= ratio))]
    elif fixed_window == 'full':
        t1, t2 = tlo + 0.3*(tT - tlo), tT + 0.5*(thi - tT); reached = [None, None]
    else:
        t1, t2 = tT + fixed_window[0]*tau, tT + fixed_window[1]*tau; reached = [None, None]
    ks = np.array(kap_units)*np.sqrt(PT)*aT
    n = len(ks)
    y1 = bg(t1)
    # initial data in (zeta, zetadot): (1,0) and (0,1/tau) -> (Psi, F)
    Ps0 = np.zeros(2*n); F0 = np.zeros(2*n)
    for i, k in enumerate(ks):
        M = PsF_from_zeta(law, pot, y1, k)
        Mi = np.linalg.inv(M)
        Ps0[2*i], F0[2*i] = Mi @ np.array([1.0, 0.0])
        Ps0[2*i+1], F0[2*i+1] = Mi @ np.array([0.0, 1.0/tau])
    Y0 = np.concatenate([y1, Ps0, F0])
    sc = np.concatenate([np.abs(Ps0), np.abs(F0)]) + 1e-30
    pairmax = np.maximum(sc[:2*n], 1e-30).reshape(n, 2).max(axis=1).repeat(2); fmax = sc[2*n:].reshape(n, 2).max(axis=1).repeat(2)
    atol = np.concatenate([[1e-13, 1e-18, 1e-18, 1e-12, 1e-30], 1e-11*pairmax, 1e-11*fmax])
    sol = solve_ivp(pert_rhs, (t1, t2), Y0, args=(law, pot, ks), method='DOP853', rtol=1e-10, atol=atol, dense_output=True)
    assert sol.success, sol.message
    ts = np.unique(np.concatenate([np.linspace(t1, t2, 3000), tT + tau*np.linspace(-3, 3, 1201)]))
    ts = ts[(ts >= t1) & (ts <= t2)]
    Ys = sol.sol(ts)
    rows = []
    w2 = np.array([[omega2(law, pot, Ys[:5, j], k) for j in range(len(ts))] for k in ks])
    for i, k in enumerate(ks):
        z = np.empty((2, len(ts)))
        for j in range(len(ts)):
            for m in (0, 1):
                z[m, j] = zeta_and_dot(law, pot, Ys[:5, j], k, Ys[5 + 2*i + m, j], Ys[5 + 2*n + 2*i + m, j])[0]
        neg = np.sqrt(np.maximum(-np.nan_to_num(w2[i], nan=0.0, posinf=0.0, neginf=0.0), 0))
        E = float(np.trapezoid(neg, ts))
        tneg = ts[w2[i] < 0]
        rows.append({'kappa_T*tau': float(kap_units[i]), 'frozen': float(z[0, -1]), 'max_frozen': float(np.max(np.abs(z[0]))),
                     'from_zdot': float(z[1, -1]), 'max_from_zdot': float(np.max(np.abs(z[1]))),
                     'max_abs_Psi_frozen': float(np.max(np.abs(Ys[5 + 2*i]))), 'max_abs_F_sqrtPT_frozen': float(np.max(np.abs(Ys[5 + 2*n + 2*i]))*np.sqrt(PT)),
                     'E_wkb': E, 'neg_band_duration_over_tau': float((tneg.max() - tneg.min())/tau) if len(tneg) else 0.0,
                     'omega2_at_H0_tau2': float(omega2(law, pot, bg(tT), k)*tau**2)})
    d1, d2 = derived(law, pot, bg(t1)), derived(law, pot, bg(t2))
    out = {'label': label, 'tau': float(tau), 'P_T': float(PT), 'r_T=Hdot/P': float(dT['Hdot']/PT), 't1_minus_tT_over_tau': float((t1 - tT)/tau), 't2_minus_tT_over_tau': float((t2 - tT)/tau),
           'ratio_reached_before_after': reached, 'N1_minus_NT': float(d1['N'] - dT['N']), 'N2_minus_NT': float(d2['N'] - dT['N']),
           'fp_at_t1': float(d1['fp']), 'fp_at_t2': float(d2['fp']), 'rows': rows}
    return out


if __name__ == '__main__':
    kap = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0]
    res = {}
    cases = [('GR_control', GRLaw(), 11.5)]
    for s_ in (0.01, 0.1, 1/3, 0.9):
        cases.append(('s=%.3g rw=1' % s_, Law(s=s_), 11.5))
    for rw in (10, 100, 1000):
        cases.append(('s=0.333 rw=%d' % rw, Law(s=1/3, rho_w=3e-7*rw), 11.5))
    for rw in (10, 100, 1000):
        cases.append(('s=0.01 rw=%d' % rw, Law(s=0.01, rho_w=3e-7*rw), 11.5))
    cases.append(('s=0.333 rw=1 L=12.3 (slow approach)', Law(s=1/3), 12.3))
    for label, law, L in cases:
        pot = Pot(L=L)
        res[label] = {}
        for wname, win in (('rule30', None), ('fixed[-3,0.3]', (-3.0, 0.3)), ('full', 'full')):
            if isinstance(law, GRLaw):
                continue      # GR control is done in v4_bounce.py (the window start was before the run start here)
            if L > 12 and wname == 'full':
                continue      # first attempt did not finish in 15 minutes (long dark-energy phase, many oscillations); skipped
            try:
                kk_ = kap if wname != 'full' else [1e-3, 1e-2, 1e-1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0]
                r = study(law, pot, kk_, label, fixed_window=win)
            except Exception as ex:
                res[label][wname] = {'error': repr(ex)}; print(label, wname, 'ERROR', repr(ex)); continue
            res[label][wname] = r
            fr = [x['max_frozen'] for x in r['rows']]; E = [x['E_wkb'] for x in r['rows']]; zz = [abs(x['max_from_zdot']) for x in r['rows']]
            print('%-22s %-13s r_T=%+.3f win=[%.1f,%.1f]tau dN=[%.2f,%.2f] maxfrozen=%.3f(k=%g) frozen_out[1e-3,1,10]=%.4f %.4f %.4f Emax=%.3f(k=%g) max_from_zdot=%.2f(k=%g)'
                  % (label[:22], wname, r['r_T=Hdot/P'], r['t1_minus_tT_over_tau'], r['t2_minus_tT_over_tau'], r['N1_minus_NT'], r['N2_minus_NT'],
                     max(fr), kk_[int(np.argmax(fr))], r['rows'][0]['frozen'], r['rows'][4]['frozen'], r['rows'][8]['frozen'], max(E), kk_[int(np.argmax(E))], max(zz), kk_[int(np.argmax(zz))]), flush=True)
    json.dump(res, open('v1c_turnaround.json', 'w'), indent=1)
