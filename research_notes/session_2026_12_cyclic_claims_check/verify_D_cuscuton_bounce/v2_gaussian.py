#!/usr/bin/env python3
"""V2: Gaussian ceiling and effective Friedmann law. Own r (declared): mu = 0.7, U0 = 0.25, chi0 = 1."""
import json
import numpy as np
import mpmath as mp
import sympy as sp
from vlib import Gauss

out = {}
# symbolic
x, r, U0, mu, chi0 = sp.symbols('x r U0 mu chi0', positive=True)
c = x*chi0
U = -U0*sp.exp(-c**2/(2*chi0**2))
Up = sp.diff(-U0*sp.exp(-sp.Symbol('c')**2/(2*chi0**2)), sp.Symbol('c')).subs(sp.Symbol('c'), c)
Hx = Up/(3*mu**2)
ratio = sp.simplify(3*Hx**2/(-U))
ratio_r = sp.simplify(ratio.subs(U0, r*3*mu**4*chi0**2/2))
out['3H^2/|U| in terms of r'] = str(ratio_r)
xs = sp.solve(sp.diff(ratio_r, x), x)
out['argmax x'] = [str(v) for v in xs]
out['max 3H^2/|U|'] = str(sp.simplify(ratio_r.subs(x, sp.sqrt(2))))
cs = sp.Symbol('c')
Upp = sp.diff(-U0*sp.exp(-cs**2/(2*chi0**2)), cs, 2)
den = sp.simplify((3*mu**4 - 2*Upp).subs(cs, x*chi0).subs(U0, r*3*mu**4*chi0**2/2)/(3*mu**4))
out['denominator/(3mu^4)'] = str(den)
out['denominator minimum (x = 0)'] = str(sp.simplify(den.subs(x, 0))) + '  -> positive iff r < 1'
out['ceiling bound'] = 'r/e < 1/e = %.6f' % float(mp.e**-1)

# quoted numbers: 0.1962 and 0.0875
r_q = 0.1962*float(mp.e)
mu4 = 0.0875/(3*(1 - r_q))
out['quoted: r from 0.1962'] = r_q
out['quoted: mu from 0.0875 and r'] = mu4**0.25
out['quoted: Upp(0) = r*3mu^4/2'] = r_q*3*mu4/2
out['quoted: phidot_b^2 from Hdot_b = 0.05714'] = 0.05714*0.0875/(r_q*3*mu4/2)
out['quoted: note'] = 'U0 and chi0 are fixed separately only if V(phi_b) is known: U0 - V_b = phidot_b^2/2 = 0.05, chi0^2 = U0/0.05. The set (mu=0.5, U0=0.05, chi0=1) assumes V_b = 0.'
out['rounding band: r from 0.19615..0.19625'] = [0.19615*float(mp.e), 0.19625*float(mp.e)]

# own numbers
g = Gauss(0.7, 0.25, 1.0)
out['own r'] = g.r
f = lambda xx: 3*g.H(xx)**2/abs(g.U(xx))
xm = mp.findroot(lambda xx: mp.diff(lambda q: (g.r/2)*q**2*mp.e**(-q**2/2), xx), 1.3)
out['own numeric argmax, max'] = [float(xm), float((g.r/2)*xm**2*mp.e**(-xm**2/2)), g.r/float(mp.e)]
xx = np.linspace(-8, 8, 160001)
E = g.E(xx); H = g.H(xx)
out['grid max 3H^2/|U|'] = float(np.max(3*H**2/np.abs(g.U(xx))))
out['grid max 3H^2/rho'] = float(np.max(3*H**2/E))
out['bound (r/e)/(1+r/e)'] = (g.r/np.e)/(1 + g.r/np.e)
out['universal bound (1/e)/(1+1/e)'] = (1/np.e)/(1 + 1/np.e)
# monotonic rho(|chi|): single valued H^2(rho)
pos = xx > 0
out['rho monotonic decreasing in |chi| (grid)'] = bool(np.all(np.diff(E[pos]) < 0))
out['rho_max = U0 at chi = 0'] = [float(E[len(xx)//2]), g.U0]
out['rho >= |U| everywhere'] = bool(np.all(E >= np.abs(g.U(xx)) - 1e-18))
# Lambert form check
h0 = g.U0/(3*g.mu**2*g.chi0)
errs = []
for xv in (0.3, 0.8, 1.5, 2.5, 4.0):
    Hh = g.H(xv)
    br = 0 if xv < 1 else -1
    W = mp.lambertw(-(Hh/h0)**2, br)
    rho_l = 3*Hh**2 + g.U0*mp.e**(W/2)
    errs.append(float(abs(rho_l - g.E(xv))/g.E(xv)))
out['Lambert form rho = 3H^2 + U0 exp(W_b(-(H/h0)^2)/2), relative errors (b = 0 for |x|<1, -1 for |x|>1)'] = errs
out['H(rho) two valued in sign, H^2(rho) single valued; rho(H^2) two branches meeting at |x| = 1 (max |H|)'] = True
# low density law
tab = []
for xv in (3.0, 4.0, 5.0, 6.0, 7.0):
    rho = g.E(xv)
    tab.append({'x': xv, 'rho/U0': float(rho/g.U0), '3H^2/rho': float(3*g.H(xv)**2/rho),
                'law r (rho/U0) ln(U0/rho)': float(g.r*(rho/g.U0)*np.log(g.U0/rho))})
out['low density: 3H^2/rho versus r (rho/U0) ln(U0/rho)'] = tab
out['GR limit'] = 'needs 3H^2/|U| >> 1; the ceiling r/e < 0.368 forbids it at every chi'
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
