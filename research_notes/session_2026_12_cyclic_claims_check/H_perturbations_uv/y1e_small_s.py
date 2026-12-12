#!/usr/bin/env python3
"""Y1e: strongly screened turnarounds (small s = f'(rho_t)): does the negative-omega^2 window become long, and do modes really grow?
Added after seeing y1b/y1d (not in the first declaration): the window of 3H^2 < delta scales like 1/s, so small s is the dangerous corner.
Measure: frozen initial data (zeta = 1, Pi = 0) at the start of the window; max |zeta| reached and zeta at the end; and E_wkb.
The window starts where 3H^2 = 100 delta (GR regime) and ends at t_T + 0.2 tau.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from ylib import rhs, derived, AB
from y1b_cs2_map import attractor_cycle

out = {}
for s in (1/3, 0.1, 0.03, 0.01):
    law, pot, sol, ev = attractor_cycle(s)
    turns = [e for e in ev if e['kind'] == 'turnaround']
    bounces = [e for e in ev if e['kind'] == 'bounce']
    T = turns[1]
    tT, PT, aT = T['t'], T['P'], np.exp(T['N'])
    tau = 1/np.sqrt(PT)
    tb_prev = max(b['t'] for b in bounces if b['t'] < tT)
    g = lambda t: 3*derived(law, pot, sol.sol(t))['H']**2/derived(law, pot, sol.sol(t))['delta'] - 100.0
    tg0 = np.linspace(tb_prev + 10, tT - 1e-3, 4000)
    gv = np.array([g(t) for t in tg0])
    idx = np.where(gv > 0)[0]
    t1 = tg0[idx[-1]]
    t2 = tT + 0.2*tau
    kap = np.logspace(-2, 2, 33)
    ks = kap*np.sqrt(PT)*aT
    tg = np.linspace(t1, t2, 40001)
    y = sol.sol(tg)
    E = []
    for k in ks:
        A, B, _ = AB(law, pot, y, k)
        E.append(float(np.trapezoid(np.sqrt(np.clip(-B/A, 0, None)), tg)))
    n = len(ks)

    def f(t, Y):
        o = np.empty_like(Y)
        o[:4] = rhs(t, Y[:4], law, pot)
        A, B, _ = AB(law, pot, Y[:4], ks)
        o[4:4 + n] = Y[4 + n:]/A
        o[4 + n:] = -B*Y[4:4 + n]
        return o
    A1, B1, _ = AB(law, pot, sol.sol(t1), ks)
    Y0 = np.concatenate([sol.sol(t1), np.ones(n), np.zeros(n)])
    r = solve_ivp(f, (t1, t2), Y0, method='DOP853', rtol=1e-10, atol=np.concatenate([[1e-14, 1e-18, 1e-18, 1e-12], 1e-12*np.ones(n), 1e-12*A1*np.sqrt(np.abs(B1/A1))]), dense_output=True)
    Z = r.sol(tg)[4:4 + n]
    zmax = np.abs(Z).max(axis=1)
    zend = Z[:, -1]
    im = int(np.argmax(E))
    jm = int(np.argmax(zmax))
    out['s=%.4g' % s] = {'tau': tau, 'window_start_(t1-tT)/tau': float((t1 - tT)/tau), 'kappa_units': kap.tolist(), 'E_wkb': E,
                         'max_abs_zeta_frozen_start': zmax.tolist(), 'zeta_end_frozen_start': zend.tolist(),
                         'worst_E': {'kappa': float(kap[im]), 'E': E[im], 'exp(E)': float(np.exp(E[im]))},
                         'worst_actual': {'kappa': float(kap[jm]), 'max_abs_zeta': float(zmax[jm])},
                         'P_T': PT, 'dN_cycle': bounces[-1]['N'] - bounces[-2]['N']}
    print('s=%.3g tau=%.4g window start %.3g tau; worst E_wkb=%.3f at kappa=%.3g (exp=%.3g); max|zeta|=%.4f at kappa=%.3g' % (
        s, tau, (t1 - tT)/tau, E[im], kap[im], np.exp(E[im]), zmax[jm], kap[jm]))
    print('   kappa   :', ' '.join('%7.3g' % v for v in kap[::4]))
    print('   E_wkb   :', ' '.join('%7.3f' % v for v in E[::4]))
    print('   max|z|  :', ' '.join('%7.3f' % v for v in zmax[::4]))
    print('   z_end   :', ' '.join('%7.3f' % v for v in zend[::4]))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
