#!/usr/bin/env python3
"""V5e: (1) tensor mode equation for GR + canonical scalar + cuscuton from the covariant equations (c_t^2).
(2) addition to D7(iii): the Hayward tower law of task K written as a cuscuton function, and whether it can bounce when flat."""
import json
import sympy as sp

out = {}
t, x, y, z = sp.symbols('t x y z', real=True)
X4 = [t, x, y, z]
eps, mu, k = sp.symbols('epsilon mu k', positive=True)
a = sp.Function('a', positive=True)(t)
h = sp.Function('h')(t)
p0 = sp.Function('phi0')(t); c0 = sp.Function('chi0')(t)
V = sp.Function('V'); U = sp.Function('U')
hh = eps*h*sp.cos(k*z)
g = sp.diag(-1, a**2*(1 + hh), a**2*(1 - hh), a**2)
gi = g.inv()
Gam = [[[sum(gi[l, r]*(sp.diff(g[r, m], X4[n]) + sp.diff(g[r, n], X4[m]) - sp.diff(g[m, n], X4[r])) for r in range(4))/2
         for n in range(4)] for m in range(4)] for l in range(4)]
def ric(m, n):
    return (sum(sp.diff(Gam[l][m][n], X4[l]) for l in range(4)) - sum(sp.diff(Gam[l][m][l], X4[n]) for l in range(4))
            + sum(Gam[l][l][r]*Gam[r][m][n] for l in range(4) for r in range(4)) - sum(Gam[l][n][r]*Gam[r][m][l] for l in range(4) for r in range(4)))
R = {i: ric(i, i) for i in range(4)}
Rs = sum(gi[i, i]*R[i] for i in range(4))
cd = sp.diff(c0, t)
P = -mu**2*cd - U(c0)                       # chidot > 0, homogeneous fields are not perturbed by a tensor mode at first order
Lphi = sp.diff(p0, t)**2/2 - V(p0)
def Exx(i):
    return R[i] - g[i, i]*Rs/2 - g[i, i]*(Lphi + P)     # T_ii = g_ii (L_phi + P) for homogeneous fields
e1 = sp.diff(Exx(1)/g[1, 1] - Exx(2)/g[2, 2], eps).subs(eps, 0).doit()
e1 = sp.simplify(e1/sp.cos(k*z))
out['tensor equation (E^x_x - E^y_y at first order) = 0'] = str(e1)
H = sp.Symbol('H')
tens = sp.simplify(e1.subs(sp.diff(a, t), a*H))
out['tensor equation with H'] = str(tens)
hdd = sp.solve(tens, sp.diff(h, t, 2))[0]
out['hddot ='] = str(sp.simplify(hdd))
out['c_t^2 = coefficient of -(k^2/a^2) h'] = str(sp.simplify(-sp.diff(hdd, h)*a**2/k**2))

# (2) Hayward tower: H^2 = (1/l^2) u/(1+u), u = rho/rho_c, rho_c = 3/l^2 (M_Pl = 1): 3H^2 = rho/(1 + rho/rho_c)
rho, rc, kap = sp.symbols('rho rho_c kappa', positive=True)
U_tower = sp.simplify(rho/(1 + rho/rc) - rho)
out['tower law as constraint field: U = 3H^2 - rho ='] = str(sp.factor(U_tower)) + '  (= -rho^2/(rho_c + rho))'
out['tower: 3H^2(rho) derivative'] = str(sp.simplify(sp.diff(rho/(1 + rho/rc), rho))) + ' > 0: H never returns to zero at rho > 0, so a FLAT universe on the tower law does not bounce; task K bounce needs the curvature term: H^2 = s(u) - kappa'
U_lqc = sp.simplify(rho*(1 - rho/rc) - rho)
out['repo cuscuton sector law: U ='] = str(U_lqc) + ' ; 3H^2 = rho(1 - rho/rho_c) vanishes at rho = rho_c: flat bounce'
out['max H: tower'] = 'H -> sqrt(rho_c/3) = c/l as rho -> infinity (saturation)'
out['max H: LQC-type'] = 'H_max = sqrt(rho_c/12) = c/(2l) at rho = rho_c/2'
out['remark'] = 'two different modified Friedmann laws coexist in the repo; they agree only to first order in rho/rho_c: tower 3H^2 = rho(1 - rho/rho_c + ...), LQC-type 3H^2 = rho(1 - rho/rho_c)'
out['series tower'] = str(sp.series(rho/(1 + rho/rc), rho, 0, 4))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
