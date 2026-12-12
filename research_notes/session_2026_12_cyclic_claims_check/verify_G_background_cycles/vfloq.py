#!/usr/bin/env python3
"""Functions settle() and floquet() shared by v5c (same code as in v5a_floquet.py, where they were first used)."""
import numpy as np
from scipy.integrate import solve_ivp
from vlib import PotA, PotB, Model, table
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

