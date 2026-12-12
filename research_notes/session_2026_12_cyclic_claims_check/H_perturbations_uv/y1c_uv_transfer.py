#!/usr/bin/env python3
"""Y1c: short-wave transfer through H = 0 (turnaround s > 0 or bounce s < 0), scaling limit kappa -> infinity.

From y2_action_hl.json (UV scaling limit, h = kappa H fixed, no HL terms):
  A/a^3 -> P kappa^2/(h^2 + P delta),  c_s^2 -> (h^2 + (P + 2 Hdot) delta)/(h^2 + P delta),  delta = P + Hdot.
Near H = 0: H = Hdot t, Hdot = -s P (s = f'(rho) : s > 0 turnaround, s < 0 bounce; s = 1 is GR), delta = (1 - s) P.
With x = h/sqrt(P delta):   d/dx[ zeta_x/(1 + x^2) ] + lam^2 (x^2 + 1 - 2 s)/(1 + x^2)^2 zeta = 0,  lam = sqrt(1 - s)/|s|.
The equation has NO k in it: every short mode gets the same transfer matrix.
In/out states: exact GR-region modes f = (1 + i lam x) exp(-i lam x) (solve the equation with 1 + x^2 -> x^2), unit Wronskian norm.
Bogoliubov beta = (f*_out, zeta). Convergence in the matching point X is checked.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp


def beta(s, X=400.0):
    lam = np.sqrt(1 - s)/abs(s)
    Ax = lambda x: 1/(1 + x*x)
    Bx = lambda x: lam*lam*(x*x + 1 - 2*s)/(1 + x*x)**2

    def f_gr(x):
        # exact solution of the full equation is not known; this is the asymptotic (x^2 >> 1) one, improved to O(1/x^2) below by matching at large X
        z = (1 + 1j*lam*x)*np.exp(-1j*lam*x)
        zx = lam*lam*x*np.exp(-1j*lam*x)
        return z, zx

    def rhs(x, y):
        z = y[0] + 1j*y[1]
        Pi = y[2] + 1j*y[3]
        dz = Pi/Ax(x)
        dP = -Bx(x)*z
        return [dz.real, dz.imag, dP.real, dP.imag]
    z0, zx0 = f_gr(-X)
    P0 = Ax(-X)*zx0
    sol = solve_ivp(rhs, (-X, X), [z0.real, z0.imag, P0.real, P0.imag], method='DOP853', rtol=1e-12, atol=1e-14)
    z1 = sol.y[0, -1] + 1j*sol.y[1, -1]
    P1 = sol.y[2, -1] + 1j*sol.y[3, -1]
    fo, fox = f_gr(X)
    Pf = Ax(X)*fox
    # (u, w) = i (u* Pi_w - Pi_u* w); norm of f:
    nf = (1j*(np.conj(fo)*Pf - np.conj(Pf)*fo)).real
    nin = (1j*(np.conj(z0)*P0 - np.conj(P0)*z0)).real
    al = 1j*(np.conj(fo)*P1 - np.conj(Pf)*z1)/np.sqrt(abs(nf*nin))
    be = 1j*(fo*P1 - Pf*z1)/np.sqrt(abs(nf*nin))
    return lam, abs(al)**2, abs(be)**2, nf, nin


out = {'equation': 'd/dx[zeta_x/(1+x^2)] + lam^2 (x^2+1-2s)/(1+x^2)^2 zeta = 0, lam = sqrt(1-s)/|s|', 'rows': [], 'convergence': []}
for s in (1/3, 0.9, 0.99):
    for X in (100.0, 400.0, 1600.0):
        lam, a2, b2, nf, nin = beta(s, X)
        out['convergence'].append({'s': s, 'X': X, 'beta2': b2, 'alpha2_minus_beta2': a2 - b2})
for s in (0.999, 0.99, 0.9, 0.75, 0.6, 0.5, 1/3, 0.2, 0.1, -0.5, -1.0, -2.0):
    lam, a2, b2, nf, nin = beta(s, 400.0)
    row = {'s=f_prime=-Hdot/P': s, 'kind': 'turnaround' if s > 0 else 'bounce', 'lam': lam, 'cs2_UV_at_H0': 1 - 2*s, 'beta2': b2, 'alpha2-beta2': a2 - b2,
           'window_in_time_times_kappa': 2*lam}
    out['rows'].append(row)
    print('s=%7.4f lam=%8.4f cs2(H=0)=%7.3f |beta|^2=%.4e  |alpha|^2-|beta|^2=%.6f' % (s, lam, 1 - 2*s, b2, a2 - b2))
out['note'] = ('|beta|^2 does not depend on k in this limit. With omega = kappa (no HL terms) the produced energy density per turnaround is '
               '|beta|^2 * integral d^3kappa/(2 pi)^3 kappa = |beta|^2 Lambda^4/(8 pi^2): it is set by the cutoff Lambda, not by the turnaround scale. '
               'GR (s -> 1): lam -> 0 and beta -> 0.')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
for c in out['convergence']:
    print(c)
