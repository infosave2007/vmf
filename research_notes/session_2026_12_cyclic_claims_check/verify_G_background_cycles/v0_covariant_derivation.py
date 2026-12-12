#!/usr/bin/env python3
"""v0: covariant derivation of the background equations used by the verifier.
Einstein tensor of flat FRW computed from the metric (Christoffel, Riemann, Ricci) with sympy,
cuscuton stress tensor T_ab = P_X d_a chi d_b chi + g_ab P and field equation nabla_a(P_X nabla^a chi) + P_chi = 0
for P = -mu^2 sqrt(2X) - U(chi), X = -g^{ab} d_a chi d_b chi / 2, chidot > 0, signature (-,+,+,+), 8 pi G = 1.
Then the 'law' form 3H^2 = F(E), Hdot = -(E+P) F'/2, chidot = (1 - F')(E+P)/mu^2 is checked for the LQC function
and for a general branch."""
import json
import sympy as sp
t, x, y, z = sp.symbols('t x y z', real=True)
mu, rc = sp.symbols('mu rho_c', positive=True)
a = sp.Function('a', positive=True)(t)
chi = sp.Function('chi', real=True)(t)
U = sp.Function('U')
rho, p = sp.Function('rho')(t), sp.Function('p')(t)
X4 = [t, x, y, z]
g = sp.diag(-1, a**2, a**2, a**2); gi = g.inv()
def Gam(l, m, n):
    return sum(gi[l, s]*(sp.diff(g[s, m], X4[n]) + sp.diff(g[s, n], X4[m]) - sp.diff(g[m, n], X4[s])) for s in range(4))/2
G3 = [[[sp.simplify(Gam(l, m, n)) for n in range(4)] for m in range(4)] for l in range(4)]
def Ric(m, n):
    r = 0
    for l in range(4):
        r += sp.diff(G3[l][m][n], X4[l]) - sp.diff(G3[l][m][l], X4[n])
        for s in range(4):
            r += G3[l][l][s]*G3[s][m][n] - G3[l][n][s]*G3[s][m][l]
    return sp.simplify(r)
R = sp.Matrix(4, 4, lambda m, n: Ric(m, n))
Rs = sp.simplify(sum(gi[m, n]*R[m, n] for m in range(4) for n in range(4)))
Gein = sp.simplify(R - g*Rs/2)
H = sp.diff(a, t)/a
out = {}
out['G_tt - 3H^2'] = str(sp.simplify(Gein[0, 0] - 3*H**2))
out['G_xx/a^2 + 2 Hdot + 3 H^2'] = str(sp.simplify(Gein[1, 1]/a**2 + 2*sp.diff(H, t) + 3*H**2))
# cuscuton, chidot > 0
cd = sp.diff(chi, t)
Xs = sp.Symbol('X', positive=True)
P_of = -mu**2*sp.sqrt(2*Xs) - U(chi)
PX = sp.diff(P_of, Xs)
Xval = cd**2/2
sub = lambda e: sp.simplify(e.subs(Xs, Xval).subs(sp.sqrt(cd**2), cd).subs(sp.Abs(cd), cd))
dchi = [cd, 0, 0, 0]
T = sp.Matrix(4, 4, lambda m, n: sub(PX)*dchi[m]*dchi[n] + g[m, n]*sub(P_of))
T = T.applyfunc(lambda e: sp.simplify(e.subs(sp.sqrt(cd**2), cd)))
rho_chi = sp.simplify(T[0, 0]); p_chi = sp.simplify(T[1, 1]/a**2)
out['rho_chi'] = str(rho_chi); out['p_chi'] = str(p_chi)
# field equation: (1/sqrt(-g)) d_t( sqrt(-g) P_X g^{tt} chidot ) + P_chi = 0
sq = a**3
PXv = (-mu**2/cd)          # P_X at X = chidot^2/2, chidot > 0
feq = sp.simplify(sp.diff(sq*PXv*gi[0, 0]*cd, t)/sq + sp.diff(-U(chi), chi))
out['field equation (lhs = 0)'] = str(feq)                      # 3 mu^2 H - U'(chi)
out['field equation minus (3 mu^2 H - U_chi)'] = str(sp.simplify(feq - (3*mu**2*H - sp.diff(U(chi), chi))))
# Einstein equations: 3H^2 = rho + rho_chi ; -2Hdot - 3H^2 = p + p_chi  ->  2 Hdot = -(rho+p) + mu^2 chidot
Hs, Hd, cds, Es, EP = sp.symbols('H Hdot chidot E EP', real=True)
U0, U1, U2 = sp.symbols('U U1 U2', real=True)
e1 = sp.Eq(3*Hs**2, Es + U0)
e2 = sp.Eq(-2*Hd - 3*Hs**2, (EP - Es) + (-mu**2*cds - U0))
sol_Hd = sp.solve(e2.subs(U0, 3*Hs**2 - Es), Hd)[0]
out['2 Hdot + (E+P) - mu^2 chidot'] = str(sp.simplify(2*sol_Hd + EP - mu**2*cds))
# time derivative of the constraint U' = 3 mu^2 H:  U'' chidot = 3 mu^2 Hdot
sol_cd = sp.solve(sp.Eq(U2*cds, 3*mu**2*sol_Hd), cds)[0]
out['chidot'] = str(sp.simplify(sol_cd))
out['chidot - 3 mu^2 (E+P)/(3 mu^4 - 2 U2)'] = str(sp.simplify(sol_cd - 3*mu**2*EP/(3*mu**4 - 2*U2)))
r = sp.Symbol('r', real=True)
Hd_r = sp.simplify(sol_Hd.subs(cds, sol_cd).subs(U2, r*3*mu**4/2))
out['Hdot in terms of r = 2U2/(3 mu^4)'] = str(Hd_r)
out['G_R = -2 Hdot/(E+P)'] = str(sp.simplify(-2*Hd_r/EP))
out['G_R - r/(r-1)'] = str(sp.simplify(-2*Hd_r/EP - r/(r - 1)))
out['G_R at r = -1/3'] = str(sp.simplify((-2*Hd_r/EP).subs(r, sp.Rational(-1, 3))))
out['chidot*mu^2/(E+P) in terms of G_R: equals 1 - G_R ?'] = str(sp.simplify(mu**2*sol_cd.subs(U2, r*3*mu**4/2)/EP - (1 - r/(r - 1))))
# LQC function in angular form, checked against 2609.35222 eqs (theta_hubble), (rho_theta)
th = sp.Symbol('theta', real=True)
Hm = sp.sqrt(rc/12)
H_th = -Hm*sp.sin(th); U_th = -rc*sp.sin(th/2)**4; E_th = rc*sp.sin(th/2)**2
out['LQC: 3H^2 - E - U'] = str(sp.simplify(3*H_th**2 - E_th - U_th))
out['LQC: 3H^2 - E(1 - E/rho_c)'] = str(sp.simplify(3*H_th**2 - E_th*(1 - E_th/rc)))
dchi_dth = sp.simplify(sp.diff(U_th, th)/(3*mu**2*H_th))
out['LQC: dchi/dtheta'] = str(sp.simplify(dchi_dth))
out['LQC: dchi/dtheta - 2 Hm (1 - cos theta)/mu^2'] = str(sp.simplify(dchi_dth - 2*Hm*(1 - sp.cos(th))/mu**2))
U2_th = sp.simplify(sp.diff(sp.diff(U_th, th)/dchi_dth, th)/dchi_dth)
r_th = sp.simplify(2*U2_th/(3*mu**4))
out['LQC: r(theta)'] = str(sp.simplify(r_th))
out['LQC: G_R = r/(r-1) - cos(theta)'] = str(sp.simplify(r_th/(r_th - 1) - sp.cos(th)))
out['LQC: r at theta -> 0'] = str(sp.limit(r_th, th, 0, '+'))
out['LQC: r at theta = pi (bounce)'] = str(sp.simplify(r_th.subs(th, sp.pi)))
# law form
E = sp.Symbol('E', positive=True)
F = E*(1 - E/rc)
out['LQC law: F_E = 1 - 2E/rho_c ; chidot mu^2/(E+P) = 1 - F_E'] = str(sp.simplify(1 - sp.diff(F, E)))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
