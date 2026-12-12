#!/usr/bin/env python3
"""D1: background relations of cuscuton + canonical scalar from the minisuperspace Lagrangian with lapse.

Conventions: M_Pl = 1 (reduced), signature (-,+,+,+), ds^2 = -N^2 dt^2 + a^2 e^{2 beta_i} dx_i^2
(Bianchi I with one shear variable beta for the extension; beta = 0 is flat FLRW).
L_chi = s mu^2 sqrt(X) - U(chi), X = chidot^2/N^2, sqrt(X) = e chidot / N with e = sign(chidot).
"""
import json
import sympy as sp

t = sp.symbols('t', real=True)
mu = sp.symbols('mu', positive=True)
s, e = sp.symbols('s e', real=True)          # s = sign in front of mu^2 sqrt(X); e = sign(chidot); s^2 = e^2 = 1
a = sp.Function('a', positive=True)(t)
N = sp.Function('N', positive=True)(t)
phi = sp.Function('phi', real=True)(t)
chi = sp.Function('chi', real=True)(t)
bet = sp.Function('beta', real=True)(t)       # Misner shear variable (beta_+), M_Pl = 1
V = sp.Function('V')
U = sp.Function('U')

ad, pd, cd, bd = [sp.diff(f, t) for f in (a, phi, chi, bet)]
# sqrt(-g) (R/2) -> (a^3/N) (-3 H^2 + 3 betadot^2) after dropping a total derivative
L = (-3*a*ad**2/N + 3*a**3*bd**2/N + a**3*pd**2/(2*N) - N*a**3*(V(phi) + U(chi))
     + s*mu**2*a**3*e*cd)                      # N sqrt(h) s mu^2 (e chidot/N) : lapse drops out

def EL(q):
    return sp.diff(L, q) - sp.diff(sp.diff(L, sp.diff(q, t)), t)

H, Hd, pdot, cdot, sig2 = sp.symbols('H Hdot phidot chidot rho_sigma', real=True)
Up, Upp, Vp, Ub, Vb = sp.symbols('Up Upp Vp U V', real=True)

def onshell(expr):
    expr = expr.subs(N, 1).doit()
    expr = expr.subs({sp.diff(a, t, 2): a*(Hd + H**2)})
    expr = expr.subs({sp.diff(a, t): a*H})
    expr = expr.subs({sp.diff(U(chi), chi): Up, sp.diff(V(phi), phi): Vp, U(chi): Ub, V(phi): Vb})
    expr = expr.subs({sp.diff(chi, t): cdot, sp.diff(phi, t): pdot})
    return sp.simplify(expr)

out = {}
# lapse: Friedmann constraint
eN = sp.simplify(onshell(sp.diff(L, N)) / a**3)
rho_sig = 3*sp.diff(bet, t)**2
out['lapse_eq_(=0)'] = str(eN)
fried = sp.simplify(eN.subs(sp.diff(bet, t), 0) - (3*H**2 - pdot**2/2 - Vb - Ub))
out['friedmann_residual_flat: lapse_eq - (3H^2 - phidot^2/2 - V - U)'] = str(fried)

# chi equation: constraint
echi = sp.simplify(onshell(EL(chi)) / a**3)
out['chi_eq_(=0)'] = str(echi)
constraint_sol = sp.solve(echi, Up)[0]
out["U'(chi) ="] = str(constraint_sol)
out["quoted U' = 3 mu^2 H holds iff s*e = -1; residual at s*e=-1"] = str(sp.simplify(constraint_sol.subs(s, -1/e) - 3*mu**2*H))

# a equation: Raychaudhuri
ea = onshell(EL(a))
ea = ea.subs(sp.diff(bet, t), sp.sqrt(sig2/3))
ea = sp.simplify(ea / (3*a**2))
# use Friedmann to eliminate V+U
ea2 = sp.simplify(ea.subs(Vb, 3*H**2 - pdot**2/2 - Ub - sig2))
Hd_sol = sp.solve(ea2, Hd)[0]
out['Hdot ='] = str(sp.simplify(Hd_sol))
# time derivative of the constraint: Upp*chidot = -3 s e mu^2 Hdot
cons_dot = Upp*cdot - (-3*s*e*mu**2)*Hd
sol = sp.solve([Hd - Hd_sol, cons_dot], [Hd, cdot], dict=True)[0]
Hd_fin = sp.simplify(sol[Hd].subs({s: -1, e: 1}))
cd_fin = sp.simplify(sol[cdot].subs({s: -1, e: 1}))
out['Hdot(s=-1,e=+1) with shear'] = str(Hd_fin)
out['chidot(s=-1,e=+1) with shear'] = str(cd_fin)
q_Hd = Upp*pdot**2/(3*mu**4 - 2*Upp)
q_cd = 3*mu**2*pdot**2/(3*mu**4 - 2*Upp)
out['residual Hdot quoted (flat)'] = str(sp.simplify(Hd_fin.subs(sig2, 0) - q_Hd))
out['residual chidot quoted (flat)'] = str(sp.simplify(cd_fin.subs(sig2, 0) - q_cd))
out['residual Hdot with shear vs Upp (phidot^2 + 2 rho_sigma)/(3mu^4-2Upp)'] = str(
    sp.simplify(Hd_fin - Upp*(pdot**2 + 2*sig2)/(3*mu**4 - 2*Upp)))
out['residual chidot with shear vs 3mu^2 (phidot^2 + 2 rho_sigma)/(3mu^4-2Upp)'] = str(
    sp.simplify(cd_fin - 3*mu**2*(pdot**2 + 2*sig2)/(3*mu**4 - 2*Upp)))
# other sign choices: general s, e
Hd_gen = sp.simplify(sol[Hd]); cd_gen = sp.simplify(sol[cdot])
out['Hdot general (s,e)'] = str(Hd_gen)
out['chidot general (s,e)'] = str(cd_gen)
for sv, ev in ((-1, 1), (-1, -1), (1, 1), (1, -1)):
    out[f'case s={sv:+d}, e={ev:+d}'] = {
        "U'": str(constraint_sol.subs({s: sv, e: ev})),
        'Hdot': str(sp.simplify(Hd_gen.subs({s: sv, e: ev, sig2: 0}))),
        'chidot': str(sp.simplify(cd_gen.subs({s: sv, e: ev, sig2: 0}))),
        'consistent (sign of chidot equals e for phidot^2>0, positive denominator)':
            'yes if 3mu^4 - 2Upp > 0' if sv == -1 else 'only if 2Upp > 3mu^4; then Hdot < 0 always: no bounce on the s=+1 branch'}
# beta equation: shear momentum conserved
eb = onshell(EL(bet))
out['beta_eq: d/dt(6 a^3 betadot) = 0 ->'] = str(eb)
# phi equation
ephi = sp.simplify(onshell(EL(phi)).subs(sp.diff(phi, t, 2), sp.Symbol('phiddot')) / a**3)
out['phi_eq_(=0)'] = str(ephi)
# mu redundancy: chi -> chi/mu^2 removes mu
out['mu_redundant'] = 'chi = psi/mu^2: s mu^2 sqrt(X_chi) = s sqrt(X_psi), U(chi) = Utilde(psi); only the function Utilde is physical'
# bounce conditions
out['bounce_conditions'] = {
    'H=0': "U'(chi_b) = 0",
    'Hdot_b': 'Upp_b phidot_b^2 / (3 mu^4 - 2 Upp_b) > 0  <=>  0 < Upp_b < 3 mu^4/2 (minimum of U, bounded curvature)',
    'energy': 'phidot_b^2/2 + V(phi_b) = -U(chi_b) > 0 for flat space, so U must be negative at its minimum',
    'denominator_zero': 'if Upp -> 3 mu^4/2 from below with phidot != 0: chidot and Hdot diverge (pressure-type singularity, the map chi -> rho_m = 3H^2 - U has d rho_m/d chi = U\'(2Upp/(3mu^4) - 1) = 0 there: turning point, evolution cannot be continued with monotonic chi)',
    'Upp > 3mu^4/2': 'Hdot < 0 and chidot < 0: contradicts the branch e = +1; no solution on this branch'}
# identity: d rho_m / d chi
chi_s = sp.symbols('chi_s', real=True)
Uf = sp.Function('U')(chi_s)
rho_m = (sp.diff(Uf, chi_s))**2/(3*mu**4) - Uf
out['d rho_m/d chi ='] = str(sp.factor(sp.diff(rho_m, chi_s)))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
