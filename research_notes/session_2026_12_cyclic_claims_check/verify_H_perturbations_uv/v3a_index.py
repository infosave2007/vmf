#!/usr/bin/env python3
"""V3a: spectral index of the entropy field with kinetic function exp(-b phi) and of tensors on the ekpyrotic scaling solution.
Own analytic derivation (in the header) and own numerics in COSMIC time (no use of z''/z):
  background: a = (-t)^p, p = 2/c^2 = 1/eps, H = p/t, phidot = 2/(c t)  (V = -V0 exp(-c phi))
  delta chi'' + (3H - b phidot) delta chi' + k^2/a^2 delta chi = 0   (V independent of chi)
  tensors: same with b = 0.
Analytic: z = a Omega ~ (-tau)^q, q = (p - b/c)/(1 - p); nu = |q - 1/2|; n - 1 = 3 - 2 nu.
  entropy: with b/c = 1 + Delta: q = -1 - Delta/(1 - p), nu = 3/2 + Delta/(1-p), n_s - 1 = -2 Delta eps/(eps - 1)
  tensor : q = p/(1-p), nu = 1/2 - p/(1-p), n_t = 3 - 2 nu = 2 eps/(eps - 1)
Parameters are different from the builder's (c = 4.0 and 6.5). The value of Delta that gives 0.9649 is SOLVED FOR (a fit) and reported.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp


def slope(c, b, ks, x_start=300.0, x_end=1e-3):
    p = 2/c**2
    lnP = []
    t_f = -min(ks)**(-1/(1 - p))*1e-6      # common final time, far outside the horizon for all k
    for k in ks:
        # tau = -(-t)^(1-p)/(1-p);  x = -k tau
        t0 = -((1 - p)*x_start/k)**(1/(1 - p))
        def rhs(s, y):                    # s = ln(-t), t = -e^s ; y = (Re u, Im u, Re u_s, Im u_s), u_s = du/ds = t du/dt
            t = -np.exp(s)
            a = (-t)**p
            fr = 3*p - 2*b/c              # (3H - b phidot) t
            u = y[0] + 1j*y[1]; us = y[2] + 1j*y[3]
            # u_tt = (u_ss - u_s)/t^2  ->  u_ss = u_s - fr u_s - k^2 t^2/a^2 u
            uss = us - fr*us - (k*t/a)**2*u
            return [us.real, us.imag, uss.real, uss.imag]
        z0 = (-t0)**(p - b/c)
        tau0 = -(-t0)**(1 - p)/(1 - p)
        u0 = np.exp(-1j*k*tau0)/(np.sqrt(2*k)*z0)
        # du/dt = u (-i k/a - (p - b/c)/t)
        ut = u0*(-1j*k/(-t0)**p - (p - b/c)/t0)
        y0 = [u0.real, u0.imag, (t0*ut).real, (t0*ut).imag]
        sol = solve_ivp(rhs, (np.log(-t0), np.log(-t_f)), y0, method='DOP853', rtol=1e-11, atol=1e-30)
        u = sol.y[0, -1] + 1j*sol.y[1, -1]
        lnP.append(np.log(k**3*abs(u)**2))      # Omega(t_f) is common to all k
    lnk = np.log(ks)
    return float(np.polyfit(lnk, lnP, 1)[0]), [float(q) for q in np.diff(lnP)/np.diff(lnk)]


out = {'runs': []}
ks = np.geomspace(1.0, 100.0, 7)
for c in (4.0, 6.5):
    eps = c*c/2
    for Delta in (0.0, 0.01, 0.02, 0.04):
        b = c*(1 + Delta)
        sl, loc = slope(c, b, ks)
        out['runs'].append({'c': c, 'eps': eps, 'Delta': Delta, 'n_s_numeric': 1 + sl, 'n_s_formula': 1 - 2*Delta*eps/(eps - 1), 'local_slopes_spread': float(np.ptp(loc))})
        print('c=%.2f Delta=%.3f n_s num=%.6f formula=%.6f' % (c, Delta, 1 + sl, 1 - 2*Delta*eps/(eps - 1)))
    sl, loc = slope(c, 0.0, ks)
    out['runs'].append({'c': c, 'eps': eps, 'tensor': True, 'n_t_numeric': sl, 'n_t_formula': 2*eps/(eps - 1)})
    print('c=%.2f tensor n_t num=%.6f formula=%.6f' % (c, sl, 2*eps/(eps - 1)))
# sensitivity and Planck window (0.9649 +- 0.0042), for three values of c
win = {}
for c in (4.0, 5.069, 6.5):
    eps = c*c/2; g = 2*eps/(eps - 1)
    D_c, D_lo, D_hi = (1 - 0.9649)/g, (1 - 0.9691)/g, (1 - 0.9607)/g
    win['c=%g' % c] = {'dn_s/dDelta': -g, 'Delta_for_0.9649 (solved, i.e. fitted)': D_c, 'Delta_window_1sigma': [D_lo, D_hi], 'relative_width_in_b': (D_hi - D_lo)/(1 + D_c),
                       'relative_width_2sigma_in_b': 2*(D_hi - D_lo)/(1 + D_c), 'dn_s/dc_at_fixed_b': 2*(1 + D_c)/c*eps/(eps - 1) + 2*D_c*c/(eps - 1)**2,
                       'window_as_fraction_of_Delta': (D_hi - D_lo)/D_c}
out['planck_window'] = win
out['note'] = 'n_s is a one-to-one function of the free number Delta = b/c - 1 (and weakly of c). Any n_s in a wide range is reachable; the Planck value fixes Delta to +-12 percent of itself (1 sigma), i.e. b/c to +-0.19 percent. This is one parameter fitted to one observable.'
json.dump(out, open('v3a_index.json', 'w'), indent=1)
print(json.dumps(win, indent=1))
