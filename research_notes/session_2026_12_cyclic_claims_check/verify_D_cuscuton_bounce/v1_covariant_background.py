#!/usr/bin/env python3
"""V1: background relations of the cuscuton from the COVARIANT field equations (not the minisuperspace Lagrangian).

Metric: axisymmetric Bianchi I, ds^2 = -dt^2 + a^2 (e^{4b} dx^2 + e^{-2b} dy^2 + e^{-2b} dz^2); b = 0 is flat FLRW.
Matter: canonical phi(t) with V(phi); cuscuton P(X, chi) = s mu^2 sqrt(X) - U(chi), X = -g^{ab} d_a chi d_b chi,
        s = -1 is the quoted sign; e = sign(chidot).
T_ab(chi) = 2 P_X d_a chi d_b chi + g_ab P.  chi equation: P_chi + 2 nabla_a (P_X nabla^a chi) = 0.  M_Pl = 1.
"""
import json
import sympy as sp

t, x, y, z = sp.symbols('t x y z', real=True)
X4 = [t, x, y, z]
a = sp.Function('a', positive=True)(t)
b = sp.Function('b', real=True)(t)
phi = sp.Function('phi', real=True)(t)
chi = sp.Function('chi', real=True)(t)
mu = sp.Symbol('mu', positive=True)
s = sp.Symbol('s', real=True)      # sign in front of mu^2 sqrt(X)
e = sp.Symbol('e', real=True)      # sign of chidot
V = sp.Function('V')
U = sp.Function('U')

g = sp.diag(-1, a**2*sp.exp(4*b), a**2*sp.exp(-2*b), a**2*sp.exp(-2*b))
gi = g.inv()

def christoffel(g, gi):
    G = [[[0]*4 for _ in range(4)] for _ in range(4)]
    for l in range(4):
        for m in range(4):
            for n in range(4):
                G[l][m][n] = sp.simplify(sum(gi[l, r]*(sp.diff(g[r, m], X4[n]) + sp.diff(g[r, n], X4[m]) - sp.diff(g[m, n], X4[r])) for r in range(4))/2)
    return G

Gam = christoffel(g, gi)

def ricci(Gam):
    R = sp.zeros(4, 4)
    for m in range(4):
        for n in range(4):
            R[m, n] = sp.simplify(sum(sp.diff(Gam[l][m][n], X4[l]) for l in range(4)) - sum(sp.diff(Gam[l][m][l], X4[n]) for l in range(4))
                                  + sum(Gam[l][l][r]*Gam[r][m][n] for l in range(4) for r in range(4))
                                  - sum(Gam[l][n][r]*Gam[r][m][l] for l in range(4) for r in range(4)))
    return R

Ric = ricci(Gam)
Rs = sp.simplify(sum(gi[m, n]*Ric[m, n] for m in range(4) for n in range(4)))
Ein = (Ric - g*Rs/2).applyfunc(sp.simplify)

# stress tensors
dphi = [sp.diff(phi, c) for c in X4]
dchi = [sp.diff(chi, c) for c in X4]
Xphi = -sum(gi[m, n]*dphi[m]*dphi[n] for m in range(4) for n in range(4))
Xchi = -sum(gi[m, n]*dchi[m]*dchi[n] for m in range(4) for n in range(4))       # = chidot^2
sqrtX = e*sp.diff(chi, t)                                                          # |chidot| = e chidot
P = s*mu**2*sqrtX - U(chi)
PX = s*mu**2/(2*sqrtX)
T = sp.zeros(4, 4)
for m in range(4):
    for n in range(4):
        T[m, n] = dphi[m]*dphi[n] + g[m, n]*(Xphi/2 - V(phi)) + 2*PX*dchi[m]*dchi[n] + g[m, n]*P
E = (Ein - T).applyfunc(sp.simplify)

H = sp.Symbol('H', real=True)
adot = sp.diff(a, t)
Hexpr = adot/a
sqrtg = a**3

# chi equation: P_chi + 2 nabla_a(P_X nabla^a chi) = 0, nabla_a v^a = d_a(sqrt(-g) v^a)/sqrt(-g)
va = [sum(gi[m, n]*dchi[n] for n in range(4))*PX for m in range(4)]
chi_eq = -sp.Derivative(U(chi), chi).doit() + 2*sum(sp.diff(sqrtg*va[m], X4[m]) for m in range(4))/sqrtg
chi_eq = sp.simplify(chi_eq)
# phi equation
phi_eq = sp.simplify(sum(sp.diff(sqrtg*sum(gi[m, n]*dphi[n] for n in range(4)), X4[m]) for m in range(4))/sqrtg - sp.Derivative(V(phi), phi).doit())

out = {}
out['E_tt (=0): G_tt - T_tt'] = str(sp.simplify(E[0, 0]))
out['chi_eq (=0)'] = str(chi_eq)
out['phi_eq (=0)'] = str(phi_eq)

# symbols for a clean algebraic solve
Hs, H1, pd, cd, bd, Up, Upp, Vs, Us = sp.symbols('H Hdot phidot chidot bdot Up Upp V U', real=True)
def clean(expr):
    expr = expr.subs(sp.diff(a, t, 2), a*(H1 + Hs**2)).subs(sp.diff(a, t), a*Hs)
    expr = expr.subs(sp.Derivative(U(chi), chi), Up).subs(sp.diff(chi, t), cd).subs(sp.diff(phi, t), pd).subs(sp.diff(b, t), bd)
    expr = expr.subs(U(chi), Us).subs(V(phi), Vs)
    return sp.simplify(expr)

Ett = clean(E[0, 0])
rho_sigma = 3*bd**2
out['constraint: 3H^2 - (phidot^2/2 + V + U + 3 bdot^2) residual'] = str(sp.simplify(Ett - (3*Hs**2 - pd**2/2 - Vs - Us - rho_sigma)))
out['cuscuton kinetic term in T_tt'] = 'absent (2 X P_X - P = U): the sqrt(X) term carries no energy density'

ce = clean(chi_eq)
out['chi_eq cleaned'] = str(ce)
Up_sol = sp.solve(ce, Up)[0]
out["U' ="] = str(Up_sol)
out["U' with s=-1, e=+1"] = str(Up_sol.subs({s: -1, e: 1}))

# trace of spatial equations gives Hdot. Use (E_xx/g_xx + E_yy/g_yy + E_zz/g_zz)/3 and E_tt
b2 = sp.Symbol('bddot', real=True)
def clean2(expr):
    expr = expr.subs(sp.diff(b, t, 2), b2)
    return clean(expr)
tr = sp.simplify(sum(clean2(E[i, i]/g[i, i]) for i in (1, 2, 3))/3)
# tr = -(2 Hdot + 3H^2) - p_total - ... ; combine with Ett to isolate Hdot
Hdot_sol = sp.solve(sp.simplify(tr + Ett), H1)[0]
out['Hdot from Einstein eqs ='] = str(sp.simplify(Hdot_sol))
# shear equation: E_xx/g_xx - E_yy/g_yy
shear_eq = sp.simplify(clean2(E[1, 1]/g[1, 1]) - clean2(E[2, 2]/g[2, 2]))
out['shear eq (=0)'] = str(shear_eq)
out['shear eq solved: bddot ='] = str(sp.solve(shear_eq, b2)[0])

# time derivative of the constraint U'(chi) = -3 s e mu^2 H:  Upp chidot = -3 s e mu^2 Hdot
eq_c = sp.Eq(Upp*cd, (-3*s*e*mu**2*H1))
sol = sp.solve([eq_c, sp.Eq(H1, Hdot_sol)], [H1, cd], dict=True)[0]
Hd_gen = sp.simplify(sol[H1]); cd_gen = sp.simplify(sol[cd])
out['Hdot general (s, e)'] = str(Hd_gen)
out['chidot general (s, e)'] = str(cd_gen)
S = pd**2 + 2*rho_sigma
q = {s: -1, e: 1}
out['residual Hdot - Upp S/(3mu^4 - 2Upp), s=-1 e=+1'] = str(sp.simplify(Hd_gen.subs(q) - Upp*S/(3*mu**4 - 2*Upp)))
out['residual chidot - 3mu^2 S/(3mu^4 - 2Upp), s=-1 e=+1'] = str(sp.simplify(cd_gen.subs(q) - 3*mu**2*S/(3*mu**4 - 2*Upp)))
out["residual U' - 3 mu^2 H, s=-1 e=+1"] = str(sp.simplify(Up_sol.subs(q) - 3*mu**2*Hs))
# other sign branches
br = {}
for sv in (-1, 1):
    for ev in (-1, 1):
        qq = {s: sv, e: ev}
        br[f's={sv},e={ev}'] = {"U'": str(Up_sol.subs(qq)), 'Hdot': str(sp.simplify(Hd_gen.subs(qq))), 'chidot': str(sp.simplify(cd_gen.subs(qq))),
                                'sign(chidot)=e requires': '3mu^4 - 2Upp > 0' if sv*ev == -1 and ev == 1 or (sv == -1) else '2Upp - 3mu^4 > 0'}
out['branches'] = br
# consistency: for s=+1 the requirement sign(chidot) = e
cd_p = sp.simplify(cd_gen.subs({s: 1, e: 1}))
out['s=+1,e=+1: chidot'] = str(cd_p) + '  -> positive only if 2Upp > 3mu^4, then Hdot = ' + str(sp.simplify(Hd_gen.subs({s: 1, e: 1}))) + ' < 0'
# d rho_m / d chi for rho_m = 3H^2 - U with H = U'/(3mu^2)
c_ = sp.Symbol('c_')
Uf = sp.Function('U')(c_)
rho_m = 3*(sp.diff(Uf, c_)/(3*mu**2))**2 - Uf
out['d rho_m/d chi'] = str(sp.factor(sp.diff(rho_m, c_)))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
