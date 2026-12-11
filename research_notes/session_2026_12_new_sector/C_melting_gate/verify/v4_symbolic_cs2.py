"""Verifier V4: (i) Friedmann constraint with explicit time-dependent gate, concrete f = G(t) chi^4 + G2(t) chi^2
(polynomial, no Subs objects), mimetic minisuperspace; check that no dG/dt survives after eliminating lambda
by the conserved Ostrogradsky momentum.  (ii) stability map of the mimetic f(box phi) sector:
A = 3 - 2/B, c_s^2 = B/(2 - 3B) (CMR 2014 for f = gamma chi^2/2 gives gamma/(2-3gamma)); check A>0 & c_s^2>0
never simultaneously for any real B; evaluate B = f''(chi) for the CM function directly from Phi(s).
"""
import json
import sympy as sp

t = sp.symbols('t')
N, a, ph, lam, G, G2 = [sp.Function(n)(t) for n in ('N', 'a', 'phi', 'lam', 'G', 'G2')]
rho0 = sp.symbols('rho0')
chi = sp.diff(a**3 * sp.diff(ph, t) / N, t) / (N * a**3)
f = G * chi**4 + G2 * chi**2
L = -3 * a * sp.diff(a, t)**2 / N + N * a**3 * lam * (1 - sp.diff(ph, t)**2 / N**2) + N * a**3 * f - N * a**3 * rho0 / a**4
# Ostrogradsky momentum of phi
p1, p2 = sp.symbols('p1 p2')
Ls = L.subs(sp.Derivative(ph, (t, 2)), p2).subs(sp.Derivative(ph, t), p1)
P = (sp.diff(Ls, p1) - sp.diff(sp.diff(Ls, p2).subs({p1: sp.diff(ph, t), p2: sp.diff(ph, t, 2)}), t))
P = P.subs({p1: sp.diff(ph, t), p2: sp.diff(ph, t, 2)})
# N equation (Euler-Lagrange with up to second derivatives of N)
nd1, nd2, n0_ = sp.symbols('nd1 nd2 n0_')
LN = L.subs(sp.Derivative(N, (t, 2)), nd2).subs(sp.Derivative(N, t), nd1).subs(N, n0_)
back = {n0_: N, nd1: sp.diff(N, t), nd2: sp.diff(N, t, 2)}
EN = (sp.diff(LN, n0_).subs(back) - sp.diff(sp.diff(LN, nd1).subs(back), t)
      + sp.diff(sp.diff(LN, nd2).subs(back), t, 2))


def gauge(e):
    return sp.simplify(e.subs(N, 1).doit().subs(ph, t).doit())


C = sp.symbols('C')
Pg, ENg = gauge(P), gauge(EN)
lsol = sp.solve(sp.Eq(Pg, C * 1), lam)[0]
Fr = sp.simplify(ENg.subs(lam, lsol))
H = sp.symbols('H')
Fr_H = sp.simplify((Fr / a**3).subs(sp.Derivative(a, (t, 2)), sp.Symbol('add')).subs(sp.Derivative(a, t), a * H))
out = {'friedmann': str(sp.expand(Fr_H)),
       'contains_dG': bool(Fr_H.has(sp.Derivative(G, t)) or Fr_H.has(sp.Derivative(G2, t))),
       'contains_addot': bool(Fr_H.has(sp.Symbol('add')))}
# compare with 3H^2 = rho + C'/a^3 + (chi f' - f), chi = 3H
x = sp.symbols('x')
fx = G * x**4 + G2 * x**2
pred = 3 * H**2 - rho0 / a**4 - (x * sp.diff(fx, x) - fx).subs(x, 3 * H)
ratio = sp.simplify(sp.expand(Fr_H) / pred.subs({}))
out['ratio_to_expected (should be const up to C term)'] = str(sp.simplify(sp.expand(Fr_H).subs(C, 0) / pred))

# (ii) stability map
B = sp.symbols('B', real=True)
A = 3 - 2 / B
cs2 = B / (2 - 3 * B)
out['A>0 & cs2>0 solvable'] = str(sp.solve_univariate_inequality(sp.And(A > 0, cs2 > 0).args[0], B) & sp.solve_univariate_inequality(cs2 > 0, B))
s = sp.symbols('s', real=True)
Phi = sp.Rational(1, 2) * (1 + s**2 / 2 - sp.sqrt(1 - s**2) - s * sp.asin(s))
out['Phi_dd'] = str(sp.simplify(sp.diff(Phi, s, 2)))
# B = rho_c Phi''/K_m^2 with rho_c = 4 K_m^2/3
Bcm = sp.Rational(4, 3) * sp.diff(Phi, s, 2)
out['cs2_CM(s)'] = str(sp.simplify(cs2.subs(B, Bcm)))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
