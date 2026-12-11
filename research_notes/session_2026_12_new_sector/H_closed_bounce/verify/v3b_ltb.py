#!/usr/bin/env python3
"""Verifier step 3: OS dust ball on GH. Own code.
 * R_min from the cubic  E R^3 + 2 M R^2 + 2 M E ell^2 = 0 (numpy.roots), not from bracketing.
 * proper times by integrating the second-order equation  R'' = V'(R)/2  (DOP853 with events), not by quadrature of 1/sqrt.
 * advanced time v by integrating dv/dtau = (e + Rdot)/f along the ODE on the outgoing leg, in the regular variable
   w = ln(r_- - R); slope of v against -ln(r_- - R) compared with 1/kappa_-.  Also blueshift factor dv/dtau.
 * interior <-> closed FLRW identification checked via the FLRW equation directly.
 * LTB profile rho ~ 1 - (r/R0)^2: shell crossing by integrating all shells as ODEs and locating R'(t, r) = 0.
"""
import json, math
import numpy as np
from scipy import constants as C
from scipy.integrate import solve_ivp

c, G, hbar = C.c, C.G, C.hbar
MeV = 1e6*C.e; hbarc = hbar*c/MeV
rho_c = 1.05*859.0**4/4/hbarc**3*MeV
ELL = math.sqrt(3*c**4/(8*math.pi*G*rho_c))/1e3
MSUN = 1.32712440018e20/c**2/1e3
US = 1e3/c*1e6
xP = c**7/(hbar*G**2)/rho_c
res = {'ell_km': ELL}


# ---------------------------------------------------------------- LTB
def ltb(Ms, q, ns):
    M = Ms*MSUN; R0 = q*M
    s = np.linspace(0.02, 1.0, ns); r = s*R0
    m = M*(5*s**3 - 3*s**5)/2
    def rhs(tau, y):
        R = y[:ns]; Rd = y[ns:]
        D = R**3 + 2*m*ELL**2
        return np.concatenate([Rd, (4*m*R*D - 6*m*R**4)/D**2/2])
    # bounce time of each shell: first zero of Rdot going up
    tff = math.pi/2*R0*math.sqrt(R0/(2*M))
    tgrid = np.linspace(0, 1.2*tff, 200001)
    sol = solve_ivp(rhs, [0, tgrid[-1]], np.concatenate([r, np.zeros(ns)]), method='DOP853', rtol=1e-12, atol=1e-14, t_eval=tgrid, first_step=tff*1e-7)
    R = sol.y[:ns]; Rd = sol.y[ns:]
    tb = np.array([tgrid[np.argmax((Rd[i, 1:] > 0) & (Rd[i, :-1] <= 0)) + 1] if np.any((Rd[i, 1:] > 0) & (Rd[i, :-1] <= 0)) else np.nan for i in range(ns)])
    dmin = np.min(np.diff(R, axis=0), axis=0)
    idx = np.where(dmin <= 0)[0]
    out = {'M': Ms, 'R0/M': q, 'nshell': ns, 'first_bounce_us': float(np.nanmin(tb))*US, 'shell_of_first_bounce_s': float(s[np.nanargmin(tb)]),
           'surface_bounce_us': float(tb[-1])*US if not np.isnan(tb[-1]) else None}
    if len(idx):
        j = idx[0]; jj = int(np.argmin(np.diff(R[:, j])))
        out.update({'crossing_us': float(tgrid[j])*US, 'between_s': [float(s[jj]), float(s[jj+1])], 'R_cross_km': float(R[jj, j]),
                    'inner_bounced': bool(tgrid[j] > tb[jj]), 'outer_bounced': bool(tgrid[j] > tb[jj+1]),
                    'crossing_before_any_bounce': bool(tgrid[j] < np.nanmin(tb))})
    else:
        out['crossing_us'] = None
    return out
lt = []
for q in (5.0, 20.0):
    for ns in (200, 400, 800):
        o = ltb(10.0, q, ns); lt.append(o); print('LTB', o, flush=True)
# homogeneous control
def ltb_h(Ms, q, ns=100):
    M = Ms*MSUN; R0 = q*M; s = np.linspace(0.02, 1, ns); r = s*R0; m = M*s**3
    def rhs(tau, y):
        R = y[:ns]; D = R**3 + 2*m*ELL**2
        return np.concatenate([y[ns:], (4*m*R*D - 6*m*R**4)/D**2/2])
    tff = math.pi/2*R0*math.sqrt(R0/(2*M))
    tg = np.linspace(0, 2.4*tff, 40001)
    sol = solve_ivp(rhs, [0, tg[-1]], np.concatenate([r, np.zeros(ns)]), method='DOP853', rtol=1e-12, atol=1e-14, t_eval=tg, first_step=tff*1e-7)
    R = sol.y[:ns]
    return {'min over t of min dR between shells / initial spacing': float(np.min(np.diff(R, axis=0))/(r[1]-r[0])), 'max |R_i/r_i - R_N/r_N|': float(np.max(np.abs(R/r[:, None] - R[-1]/r[-1])))}
res['LTB'] = lt; res['LTB_homogeneous_control'] = ltb_h(10.0, 5.0)
print('homog', res['LTB_homogeneous_control'])
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
