#!/usr/bin/env python3
"""D2: Gaussian cuscuton potential U = -U0 exp(-chi^2/(2 chi0^2)). Ceiling of 3H^2/|U|, effective Friedmann law."""
import json
import numpy as np
import sympy as sp
from scipy.special import lambertw
from scipy.optimize import brentq

x, U0, chi0, mu, r = sp.symbols('x U0 chi0 mu r', positive=True)   # x = chi/chi0
chi = x*chi0
U = -U0*sp.exp(-x**2/2)
Up = sp.diff(U, x)/chi0
Upp = sp.diff(U, x, 2)/chi0**2
H = Up/(3*mu**2)
ratio = sp.simplify(3*H**2/(-U))
out = {}
out['3H^2/|U| as function of x=chi/chi0'] = str(ratio)
xs = sp.solve(sp.diff(ratio, x), x)
out['argmax x'] = [str(v) for v in xs]
rmax = sp.simplify(ratio.subs(x, sp.sqrt(2)))
out['max 3H^2/|U|'] = str(rmax)
rdef = 2*U0/(3*mu**4*chi0**2)
out['max in terms of r = 2U0/(3 mu^4 chi0^2)'] = str(sp.simplify(rmax/rdef)) + ' * r'
out['denominator min = 3mu^4 - 2U\'\'(0) = 3 mu^4 (1 - r)'] = str(sp.simplify((3*mu**4 - 2*Upp.subs(x, 0)) - 3*mu**4*(1 - rdef)))
out['ceiling'] = 'max_chi 3H^2/|U| = r/e, and r < 1 is required for a positive denominator, hence < 1/e = %.6f' % float(sp.exp(-1))
# consistency of the quoted 0.1962 (ratio in the run) and 0.0875 (min denominator)
r_q = 0.1962*float(sp.E)
mu4_q = 0.0875/(3*(1 - r_q))
out['quoted_run_inferred'] = {
    'r = 0.1962*e': r_q, 'mu^4 = 0.0875/(3(1-r))': mu4_q, 'mu': mu4_q**0.25, "U0/chi0^2 = U''(0) = r*3mu^4/2": r_q*3*mu4_q/2,
    'reading': 'both numbers are reproduced by mu = 0.5, U0/chi0^2 = 0.05: r = 8/15 = 0.5333, r/e = %.4f, 3mu^4 - 2*0.05 = %.4f' % ((8/15)/np.e, 3*0.0625 - 0.1),
    'Hdot_b = U\'\' phidot_b^2/den -> phidot_b^2 from quoted Hdot_b=0.05714': 0.05714*0.0875/0.05,
    'IR sound speed at bounce (literature formula, V=0): -1/3 + (2/3) r/(1-r)': -1/3 + (2/3)*(8/15)/(1 - 8/15),
    'UV sound speed at bounce point: 1 + 2 r/(1-r)': 1 + 2*(8/15)/(1 - 8/15)}
# matter density as function of chi: rho = 3H^2 - U
rho = sp.simplify((3*H**2 - U)/U0).subs(U0, sp.Rational(3, 2)*r*mu**4*chi0**2)
rho = sp.simplify(rho)
out['rho/U0 (x, r)'] = str(rho)
drho = sp.simplify(sp.diff(rho, x))
out['d(rho/U0)/dx'] = str(sp.factor(drho))
out['monotonic'] = 'd rho/dx = -x e^{-x^2/2} (1 - r (1-x^2) e^{-x^2/2}) : negative for x>0 when r<1, so rho falls monotonically with |chi|; rho_max = U0 at the bounce'
# inequalities
out['rho >= |U| always, and 3H^2 <= (r/e)|U| : 3H^2/rho <= (r/e)/(1 + r/e)'] = {'bound for r->1': (1/np.e)/(1 + 1/np.e)}
# effective Friedmann: H = h0 x e^{-x^2/2}, h0 = U0/(3 mu^2 chi0); x^2 = -W(-(H/h0)^2)
out['effective_friedmann'] = {
    'parametric': 'rho(x) = U0 [ (r/2) x^2 e^{-x^2} + e^{-x^2/2} ],  H(x) = h0 x e^{-x^2/2}, h0 = U0/(3 mu^2 chi0), 3 h0^2 = r U0/2',
    'closed form': 'rho(H) = 3H^2 + U0 exp( W_b( -(H/h0)^2 ) / 2 ), branch b = 0 for |chi| < chi0 (bounce phase), b = -1 for |chi| > chi0',
    'H2_of_rho': 'H^2 is a single valued function of rho (rho <-> |chi| is one to one); H itself has two signs; rho(H^2) is double valued (two Lambert branches)',
    'low density limit': '3H^2 ~ r (rho^2/U0) ln(U0/rho): H^2 is quadratic in rho, not linear. GR (3H^2 = rho) is never reached',
    'high density end': 'rho -> U0: 3H^2 ~ r U0 x^2/2 with x^2 ~ 2 (1 - rho/U0)/(1-r):  3H^2 ~ r (U0 - rho)/(1 - r)'}
# numeric check of the closed form and limits for own parameters
U0n, chi0n, mun = 0.6, 1.0, 1.0
rn = 2*U0n/(3*mun**4*chi0n**2); h0 = U0n/(3*mun**2*chi0n)
chk = []
for xv in (0.2, 0.7, 1.0, 1.5, 3.0, 5.0):
    Hn = h0*xv*np.exp(-xv**2/2)
    rho_n = 3*Hn**2 + U0n*np.exp(-xv**2/2)
    br = 0 if xv <= 1 else -1
    w = lambertw(-(Hn/h0)**2, br).real
    rho_cf = 3*Hn**2 + U0n*np.exp(w/2)
    chk.append({'x': xv, 'H': Hn, 'rho': rho_n, 'rho_closed_form': rho_cf, '3H^2/rho': 3*Hn**2/rho_n,
                'lowdens_approx r rho^2 ln(U0/rho)/U0 over 3H^2': (rn*rho_n**2*np.log(U0n/rho_n)/U0n)/(3*Hn**2)})
out['numeric_check_own_parameters'] = {'r': rn, 'h0': h0, 'H_max': h0*np.exp(-0.5), 'rows': chk,
                                       'max 3H^2/|U| numeric': max(3*(h0*xx*np.exp(-xx**2/2))**2/(U0n*np.exp(-xx**2/2)) for xx in np.linspace(0, 6, 60001)),
                                       'r/e': rn/np.e}
# general statement: when can GR be recovered
out['GR_recovery_condition'] = ('GR needs |U| << 3H^2 = U\'^2/(3 mu^4), i.e. (d sqrt|U|/d chi)^2 >> 3 mu^4/4. For a potential that tends to 0- '
    'only asymptotically this is impossible (sqrt|U| would reach zero at finite chi). So U must reach zero at a finite chi '
    '(e.g. U ~ -(chi_c - chi)^p with p < 2, or a sign change), or U must approach m^2 chi^2/2 (rescaled Planck mass). '
    'The repo potential U = -rho^2/rho_c reaches zero as |chi - chi_c|^(4/3).')
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
