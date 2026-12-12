#!/usr/bin/env python3
"""V4: long modes through the BOUNCE and through one whole cycle, Newtonian-gauge variables (Psi, delta phi), own background
(rational screening law, own potential, c = 4, L = 11.5 and 12.0). Frozen initial data (zeta, zetadot) = (1, 0).
Also the GR control for the turnaround (fixed window), which failed in v1c because the window start was before the run start."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from vlib import Law, GRLaw, Pot, start_on_plateau, rhs, derived, pert_rhs, zeta_and_dot, PsF_from_zeta
from v1b_background import cycles

BG_ATOL = [1e-13, 1e-18, 1e-18, 1e-12, 1e-30]


def transfer(law, pot, y1, t1, t2, ks, tau_unit):
    n = len(ks)
    Ps0 = np.zeros(2*n); F0 = np.zeros(2*n)
    for i, k in enumerate(ks):
        Mi = np.linalg.inv(PsF_from_zeta(law, pot, y1, k))
        Ps0[2*i], F0[2*i] = Mi @ np.array([1.0, 0.0])
        Ps0[2*i+1], F0[2*i+1] = Mi @ np.array([0.0, 1.0/tau_unit])
    pm = np.abs(Ps0).reshape(n, 2).max(axis=1).repeat(2) + 1e-30; fm = np.abs(F0).reshape(n, 2).max(axis=1).repeat(2) + 1e-30
    sol = solve_ivp(pert_rhs, (t1, t2), np.concatenate([y1, Ps0, F0]), args=(law, pot, ks), method='DOP853', rtol=1e-11,
                    atol=np.concatenate([BG_ATOL, 1e-13*pm, 1e-13*fm]), dense_output=True)
    assert sol.success
    ts = np.linspace(t1, t2, 4001)
    Ys = sol.sol(ts)
    rows = []
    for i, k in enumerate(ks):
        z = np.array([zeta_and_dot(law, pot, Ys[:5, j], k, Ys[5 + 2*i, j], Ys[5 + 2*n + 2*i, j])[0] for j in range(len(ts))])
        cs = None
        rows.append({'k': float(k), 'frozen_out': float(z[-1]), 'max_abs_zeta': float(np.max(np.abs(z))), 'min_zeta': float(z.min())})
    return rows


out = {}
for L in (11.5, 12.0):
    law = Law(s=1/3); pot = Pot(L=L)
    ev, info = cycles(law, pot, start_on_plateau(law, pot, -3.0), n_turn=4, budget=60)
    tt = [e for e in ev if e['kind'] == 'turnaround']; tb = [e for e in ev if e['kind'] == 'bounce']
    T = tt[2]; B = [b for b in tb if b['t'] > T['t']][0]; B0 = [b for b in tb if b['t'] < T['t']][-1]
    seg = solve_ivp(rhs, (B0['t'] - 30, B['t'] + 40), None if False else None, method='DOP853') if False else None
    # dense background from 30 time units before the previous bounce: restart from the previous turnaround
    Tprev = tt[1]
    y0 = [Tprev['phi'], Tprev['phidot'], Tprev['H'], Tprev['N'], 0.0]
    bg = solve_ivp(rhs, (Tprev['t'], B['t'] + 40), y0, args=(law, pot), method='DOP853', rtol=1e-12, atol=BG_ATOL, dense_output=True).sol
    r = {'L': L, 'dN_cycle': tt[2]['N'] - tt[1]['N'], 'rho_bounce': B['rho'], 'P_T': T['P']}
    # (1) bounce window +-20 (units 1/sqrt(rho_c))
    ab = np.exp(B['N'])
    kb_units = [1e-4, 1e-3, 1e-2, 1e-1]
    rows = transfer(law, pot, bg(B['t'] - 20), B['t'] - 20, B['t'] + 20, np.array(kb_units)*ab, 1.0)
    for row, u in zip(rows, kb_units):
        row['k/(a_b sqrt(rho_c))'] = u; row['one_minus_frozen'] = 1 - row['frozen_out']
    d1, d2 = derived(law, pot, bg(B['t'] - 20)), derived(law, pot, bg(B['t'] + 20))
    r['bounce'] = {'window': 20, 'rho_at_ends': [float(d1['rho']), float(d2['rho'])], 'H_at_ends': [float(d1['H']), float(d2['H'])], 'rows': rows}
    # (2) whole cycle: from 20 after previous bounce to 20 after this bounce (expansion, turnaround, contraction, bounce)
    tau = 1/np.sqrt(T['P']); aT = np.exp(T['N'])
    kc_units = [1e-4, 1e-3, 1e-2] if L < 11.9 else [1e-7, 1e-6, 1e-5, 1e-4]   # L = 12: modes with kappa_T tau >= 1e-4 are inside the Hubble radius at the start of the dark-energy phase (first run), so smaller k are used
    rows = transfer(law, pot, bg(B0['t'] + 20), B0['t'] + 20, B['t'] + 20, np.array(kc_units)*np.sqrt(T['P'])*aT, tau)
    for row, u in zip(rows, kc_units):
        row['kappa_T*tau'] = u; row['one_minus_frozen'] = 1 - row['frozen_out']
    r['whole_cycle'] = {'duration': B['t'] - B0['t'], 'net_efolds': B['N'] - B0['N'], 'rows': rows}
    out['L=%g' % L] = r
    print('L=%g dN=%.3f' % (L, r['dN_cycle']))
    for row in r['bounce']['rows']:
        print('  bounce k=%7.1e  1-zeta_out=%+.3e max|zeta|=%.5f' % (row['k/(a_b sqrt(rho_c))'], row['one_minus_frozen'], row['max_abs_zeta']))
    for row in r['whole_cycle']['rows']:
        print('  cycle kap_T tau=%7.1e  1-zeta_out=%+.3e max|zeta|=%.5f' % (row['kappa_T*tau'], row['one_minus_frozen'], row['max_abs_zeta']))

# GR control for the turnaround: 3H^2 = rho - rho_t, same potential; start high on the plateau so that the window fits
law = GRLaw(); pot = Pot(L=11.5)
y0 = start_on_plateau(law, pot, -3.3)
evH = lambda t, y, *a: y[2]; evH.terminal = True
s0 = solve_ivp(rhs, (0, 1e7), y0, args=(law, pot), method='DOP853', rtol=1e-12, atol=BG_ATOL, events=evH, dense_output=True)
tT = s0.t_events[0][0]; yT = s0.y_events[0][0]; dT = derived(law, pot, yT)
tau = 1/np.sqrt(dT['P'])
s1 = solve_ivp(rhs, (tT, tT + 0.35*tau), yT, args=(law, pot), method='DOP853', rtol=1e-12, atol=BG_ATOL, dense_output=True)
kap = [1e-3, 1e-2, 1e-1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0]
ks = np.array(kap)*np.sqrt(dT['P'])*dT['a']
t1 = tT - 3*tau
assert t1 > 0, (t1, tT, tau)
# two legs (before and after H = 0); zeta in GR is regular but my (Psi, F) -> zeta map is regular too (no division by H)
n = len(ks)
y1 = s0.sol(t1)
Ps0 = np.zeros(2*n); F0 = np.zeros(2*n)
for i, k in enumerate(ks):
    Mi = np.linalg.inv(PsF_from_zeta(law, pot, y1, k))
    Ps0[2*i], F0[2*i] = Mi @ np.array([1.0, 0.0]); Ps0[2*i+1], F0[2*i+1] = Mi @ np.array([0.0, 1.0/tau])
pm = np.abs(Ps0).reshape(n, 2).max(axis=1).repeat(2) + 1e-30; fm = np.abs(F0).reshape(n, 2).max(axis=1).repeat(2) + 1e-30
sol = solve_ivp(pert_rhs, (t1, tT + 0.3*tau), np.concatenate([y1, Ps0, F0]), args=(law, pot, ks), method='DOP853', rtol=1e-11,
                atol=np.concatenate([BG_ATOL, 1e-13*pm, 1e-13*fm]), dense_output=True)
ts = np.linspace(t1, tT + 0.3*tau, 3001); Ys = sol.sol(ts)
gr = []
for i, k in enumerate(ks):
    z = np.array([zeta_and_dot(law, pot, Ys[:5, j], k, Ys[5 + 2*i, j], Ys[5 + 2*n + 2*i, j])[0] for j in range(len(ts))])
    z2 = np.array([zeta_and_dot(law, pot, Ys[:5, j], k, Ys[5 + 2*i + 1, j], Ys[5 + 2*n + 2*i + 1, j])[0] for j in range(len(ts))])
    gr.append({'kappa_T*tau': kap[i], 'frozen_out': float(z[-1]), 'max_frozen': float(np.max(np.abs(z))), 'max_from_zdot': float(np.max(np.abs(z2)))})
    print('  GR turnaround kap=%6.3g frozen_out=%+.4f max=%.4f max_from_zdot=%.3f' % (kap[i], z[-1], np.max(np.abs(z)), np.max(np.abs(z2))))
out['GR_control_turnaround_fixed[-3,0.3]tau'] = {'tau': float(tau), 'r_T': float(dT['Hdot']/dT['P']), 'rows': gr}
json.dump(out, open('v4_bounce.json', 'w'), indent=1)
