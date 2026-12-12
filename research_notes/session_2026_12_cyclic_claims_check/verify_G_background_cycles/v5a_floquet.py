#!/usr/bin/env python3
"""v5a: linear test-field mode at fixed H(t) (what a lattice in an averaged metric evolves at small amplitude, k -> 0):
    u'' + 3 H(t) u' + V''(phi0(t)) u = 0  on the settled cycle.
Floquet multipliers l1, l2 (product must be exp(-3 Delta N)). Gradient energy of a frozen long mode between successive bounces
is multiplied by |l_max|^2 exp(-2 Delta N). Compared with the multiplier of the true homogeneous perturbation, exp(-3 Delta N).
Many backgrounds (potential A and B, different wells, slopes, contrasts) to see whether growth or decay is generic."""
import json, itertools
import numpy as np
from scipy.integrate import solve_ivp
from vlib import PotA, PotB, Model, table
out = {'rows': []}
KW = dict(method='DOP853', rtol=1e-12, atol=1e-14, t_max=1e5)

def settle(m, phib=2.5, mirror=False, nmax=250, tol=1e-11):
    P = m.pot.P; last = None
    for i in range(nmax):
        y0 = m.bounce_state(phib)
        rows = table(m, m.run(y0, 1, **KW), y0)
        r = rows[-1]
        if 'status' in r:
            return None, 'stuck: ' + r['status']
        new = -r['phi_b'] if mirror else np.mod(r['phi_b'], P)
        if (not mirror) and abs(r['Delta_phi/P'] - 1) > 0.3:
            last = 'not 1:1 (Delta_phi/P = %.3f)' % r['Delta_phi/P']
        elif mirror and r['n_phidot_zero'] != 1:
            last = 'phi turns %d times' % r['n_phidot_zero']
        else:
            last = None
        if abs(new - phib) < tol and last is None:
            return (new, r), None
        phib = new
    return None, last or 'no convergence in %d cycles' % nmax

def floquet(m, phib):
    def rhs(t, y):
        ph, pd, H, N, rr = y[:5]
        base = m.rhs(t, y[:5])
        vpp = m.pot.Vpp(ph)
        return base + [y[6], -3*H*y[6] - vpp*y[5], y[8], -3*H*y[8] - vpp*y[7]]
    y0 = np.concatenate([m.bounce_state(phib), [1.0, 0.0, 0.0, 1.0]])
    e_t = lambda t, y: y[2]; e_t.direction = -1; e_t.terminal = True
    e_b = lambda t, y: y[2]; e_b.direction = 1; e_b.terminal = True
    s1 = solve_ivp(rhs, (0, 1e5), y0, method='DOP853', rtol=1e-12, atol=1e-14, events=[e_t])
    y1 = s1.y_events[0][0].copy(); y1[2] = 0.0
    s2 = solve_ivp(rhs, (s1.t[-1], s1.t[-1] + 1e5), y1, method='DOP853', rtol=1e-12, atol=1e-14, events=[e_b])
    yb = s2.y_events[0][0]
    M = np.array([[yb[5], yb[7]], [yb[6], yb[8]]])
    # growth of |u| inside the cycle (transient), for the solution that starts with u = 1, u' = 0
    U = np.concatenate([s1.y[5], s2.y[5]])
    return M, float(yb[3]), float(np.max(np.abs(U)))

cases = []
for P, sig, V0, beta, C in itertools.product((6.6, 7.0, 7.3, 7.6), (0.2, 0.4, 0.8), (0.3, 1.0, 3.0), (30.0, 100.0, 300.0), (1e3,)):
    cases.append(('A', dict(P=P, sigma=sig, V0=V0, beta=beta, V_DE=12.0/C)))
for P, sig in itertools.product((8.5, 9.0, 9.5), (0.2, 0.8)):
    cases.append(('A', dict(P=P, sigma=sig, V_DE=12.0/1e5)))
for sig, w, b in itertools.product((1.0, 2.0, 4.0), (0.15, 0.25, 0.4), (0.15, 0.25, 0.5)):
    cases.append(('B', dict(sigma=sig, w=w, b=b)))
for kind, kw in cases:
    pot = PotA(**kw) if kind == 'A' else PotB(**kw)
    m = Model(pot)
    try:
        fp, why = settle(m, mirror=(kind == 'B'))
    except Exception as e:
        fp, why = None, 'error: %s' % str(e)[:60]
    row = {'kind': kind, 'par': kw}
    if fp is None:
        row['outcome'] = why
    else:
        phib, r = fp
        row['Delta_N'] = r['Delta_N']
        if not (0.03 < r['Delta_N'] < 4.0):
            row['outcome'] = 'Delta N outside (0.03, 4): not used for the lattice comparison'
        else:
            M, dN, umax = floquet(m, phib)
            ev = np.linalg.eigvals(M)
            lmax = float(np.max(np.abs(ev)))
            row.update({'phi_b': float(phib), 'multipliers': [str(complex(e)) for e in ev], 'abs_max_multiplier': lmax,
                        'det M': float(np.linalg.det(M).real), 'exp(-3 Delta N)': float(np.exp(-3*dN)),
                        'gradient energy factor per cycle |l|^2 exp(-2 Delta N)': float(lmax**2*np.exp(-2*dN)),
                        'pure a^-2 factor per cycle': float(np.exp(-2*dN)), 'max |u| inside the cycle (u(0)=1)': umax,
                        'outcome': 'decays' if lmax**2*np.exp(-2*dN) < 1 else 'grows'})
    out['rows'].append(row)
    print(json.dumps(row)[:420], flush=True)
used = [r for r in out['rows'] if 'abs_max_multiplier' in r]
out['summary'] = {'backgrounds tried': len(out['rows']), 'with a 1:1 cycle and 0.03 < Delta N < 4': len(used),
                  'gradient energy grows per cycle': sum(r['outcome'] == 'grows' for r in used), 'decays': sum(r['outcome'] == 'decays' for r in used),
                  'test-field multiplier above 1': sum(r['abs_max_multiplier'] > 1 for r in used),
                  'range of |l_max|': [min(r['abs_max_multiplier'] for r in used), max(r['abs_max_multiplier'] for r in used)] if used else None,
                  'max relative error of det M against exp(-3 Delta N)': max(abs(r['det M']/r['exp(-3 Delta N)'] - 1) for r in used) if used else None}
print(out['summary'])
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
