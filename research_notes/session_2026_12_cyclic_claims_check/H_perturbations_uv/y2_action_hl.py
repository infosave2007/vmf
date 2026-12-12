#!/usr/bin/env python3
"""Y1/Y2 (symbolic part): quadratic action of the scalar mode for cuscuton + canonical scalar, with
Horava-Lifshitz spatial terms -sqrt(h) N [c4 R3^2/M^2 + c6 (grad R3)^2/M^4].

Own derivation (not imported from D_cuscuton_bounce): ADM, non-projectable lapse N = 1 + alpha(t,x),
shift N_i = d_i beta, gauge delta phi = 0, h_ij = a^2 exp(2 zeta) delta_ij, cuscuton chi = chi0(t) + y(t,x).
Method differs from D: here a complex-free two-wave trick is avoided; one plane wave cos(k x) is used, and the
x-average of the O(eps^2) density is doubled. The cuscuton is parametrised by the background function only through
  mu^2 chidot0 = 2 (P + Hdot) =: 2 delta,  U' = 3 mu^2 H,  U'' = 3 mu^2 Hdot/chidot0   (P = phidot^2/2, M_Pl = 1).
The comparison with the D result is made at the end, after the derivation.
Output: y2_action_hl.json and y2_coeffs.pkl (lambdified later by ylib.py).
"""
import json
import pickle
import sympy as sp

x, k, eps = sp.symbols('x k epsilon', positive=True)
a, mu, Ms = sp.symbols('a mu M_s', positive=True)
c4, c6 = sp.symbols('c4 c6', real=True)
H, H1, H2, p, p1 = sp.symbols('H H1 H2 p p1', real=True)      # H, Hdot, Hddot, phidot, phiddot
Z, Zd, Al, Be, Y, Yd = sp.symbols('Z Zd Al Be Y Yd', real=True)
cd0 = sp.Symbol('cd0', positive=True)

P = p**2/2
W = 3*H**2 - P                      # V + U on the background (Friedmann constraint)
cd0_expr = 2*(P + H1)/mu**2         # from the chi equation and the Hdot equation
U1 = 3*mu**2*H
U2 = 3*mu**2*H1/cd0

cx = sp.cos(k*x)
ze, zed = eps*Z*cx, eps*Zd*cx
al, be = eps*Al*cx, eps*Be*cx
y, yd = eps*Y*cx, eps*Yd*cx

N = 1 + al
e2 = sp.exp(2*ze)
sqh = a**3*sp.exp(3*ze)
ze_x, ze_xx = sp.diff(ze, x), sp.diff(ze, x, 2)
be_x, be_xx = sp.diff(be, x), sp.diff(be, x, 2)
# Ricci scalar of h_ij = a^2 e^{2 zeta} delta_ij (3 dimensions), exact
R3 = -(4*ze_xx + 2*ze_x**2)/(a**2*e2)
# E_ij = (1/2)(hdot_ij - D_i N_j - D_j N_i); only x dependence. Christoffels of the conformally flat metric.
# E_xx/h_xx and E_yy/h_yy:
Exx = (H + zed) - (be_xx - ze_x*be_x)/(a**2*e2)
Eyy = (H + zed) - (ze_x*be_x)/(a**2*e2)
EijEij_minus_E2 = Exx**2 + 2*Eyy**2 - (Exx + 2*Eyy)**2
Nx_up = be_x/(a**2*e2)
Xc = (cd0 + yd - Nx_up*sp.diff(y, x))**2/N**2 - sp.diff(y, x)**2/(a**2*e2)   # 2X = -g^{mu nu} d chi d chi
gradR3_sq = sp.diff(R3, x)**2/(a**2*e2)
L_gr = sqh*(N*R3/2 + EijEij_minus_E2/(2*N))
L_phi = sqh*(p**2/(2*N))                                   # delta phi = 0 : kinetic part; V is inside W
L_pot = -sqh*N*(W + U1*y + U2*y**2/2)                      # V(phi0) + U(chi0 + y) expanded in y
L_cus = -mu**2*N*sqh*sp.sqrt(Xc)
L_hl = -sqh*N*(c4*R3**2/Ms**2 + c6*gradR3_sq/Ms**4)
Lden = L_gr + L_phi + L_pot + L_cus + L_hl


def xavg(e):
    return sp.integrate(sp.expand(e), (x, 0, 2*sp.pi/k))*k/(2*sp.pi)


L1 = sp.simplify(sp.diff(Lden, eps).subs(eps, 0))
L1avg = sp.simplify(xavg(L1))
L2 = sp.expand(sp.simplify(sp.diff(Lden, eps, 2).subs(eps, 0)/2, rational=True))
L2a = sp.expand(2*sp.simplify(xavg(L2)))
L2a = sp.expand(sp.simplify(L2a.subs(cd0, cd0_expr)))

out = {}
out['L1_xavg'] = str(L1avg)
out['L2_HL_part'] = str(sp.simplify(sp.expand(L2a) - sp.expand(L2a).subs({c4: 0, c6: 0})))
# do the HL terms enter the constraints?
dA, dB = sp.diff(L2a, Al), sp.diff(L2a, Be)
out['constraints_depend_on_c4_c6'] = bool(sp.diff(dA, c4) != 0 or sp.diff(dA, c6) != 0 or sp.diff(dB, c4) != 0 or sp.diff(dB, c6) != 0)
sol = sp.solve([dA, dB], [Al, Be], dict=True)[0]
out['alpha_solution'] = str(sp.simplify(sol[Al]))
Lr = sp.expand(sp.simplify(L2a.subs(sol)))
assert sp.diff(Lr, Yd, 2) == 0, 'y has no kinetic term: cuscuton is not a degree of freedom'
out['d2L_dYd2'] = '0'


def Dt(e):
    return sp.diff(e, a)*a*H + sp.diff(e, H)*H1 + sp.diff(e, H1)*H2 + sp.diff(e, p)*p1


cZ = sp.simplify(sp.diff(Lr, Yd, Z))
cY = sp.simplify(sp.diff(Lr, Yd, Y))
cZd = sp.simplify(sp.diff(Lr, Yd, Zd))
out['coefficient_Yd_Zd'] = str(cZd)
assert cZd == 0
# H3 would appear only if cZ or cY depended on H2; check
assert sp.diff(cZ, H2) == 0 and sp.diff(cY, H2) == 0
Lr0 = sp.expand(Lr - cZ*Z*Yd - cY*Y*Yd)
assert sp.simplify(sp.diff(Lr0, Yd)) == 0
Lr1 = Lr0 - (Dt(cZ)*Z + cZ*Zd)*Y - sp.Rational(1, 2)*Dt(cY)*Y**2     # integrate by parts in time
ysol = sp.solve(sp.diff(Lr1, Y), Y)[0]
out['delta_chi_solution_depends_on_c4_c6'] = bool(sp.diff(ysol, c4) != 0 or sp.diff(ysol, c6) != 0)
Lz = sp.simplify(Lr1.subs(Y, ysol))
A = sp.simplify(sp.diff(Lz, Zd, 2)/2)
C = sp.simplify(sp.diff(Lz, Zd, Z))
D = sp.simplify(sp.diff(Lz, Z, 2)/2)
assert sp.diff(C, p1) == 0 and sp.diff(C, H2) == 0 and sp.diff(cZ, p1) == 0 and sp.diff(cY, p1) == 0
B = sp.simplify(-(D - Dt(C)/2))                    # L = A Zd^2 - B Z^2
assert sp.simplify(Lz - (A*Zd**2 + C*Z*Zd + D*Z**2)) == 0
out['third_derivative_of_H_needed'] = bool(B.has(sp.Symbol('H3')))

kap = sp.Symbol('kappa', positive=True)            # k/a
dl = sp.Symbol('delta', positive=True)             # P + Hdot = mu^2 chidot/2
out['A'] = str(sp.factor(A))
out['A_depends_on_c4_c6'] = bool(sp.diff(A, c4) != 0 or sp.diff(A, c6) != 0)
A_closed = a**3*P*(k**2/a**2 + 3*P)/((k**2/a**2)*H**2 + P*(3*H**2 + P + H1))
out['A_minus_closed_form'] = str(sp.simplify(A - A_closed))
B0 = sp.simplify(B.subs({c4: 0, c6: 0}))
Bhl = sp.simplify(B - B0)
out['B_HL_part'] = str(sp.factor(Bhl))
out['B_HL_part_minus_16a3(c4 kappa^4/M^2 + c6 kappa^6/M^4)'] = str(sp.simplify(Bhl - 16*a**3*(c4*(k/a)**4/Ms**2 + c6*(k/a)**6/Ms**4)))
w2 = sp.simplify(B/A)                               # omega^2 (physical, per unit cosmic time)
w2_0 = sp.simplify(B0/A)
cs2 = sp.simplify(w2_0*a**2/k**2)
out['cs2_general'] = str(sp.factor(cs2))
out['cs2_UV_H_nonzero'] = str(sp.limit(cs2, k, sp.oo))
out['cs2_UV_at_H0'] = str(sp.simplify(sp.limit(cs2.subs(H, 0), k, sp.oo)))
out['cs2_IR_at_H0'] = str(sp.simplify(cs2.subs(k, 0).subs(H, 0)))
out['cs2_IR_general'] = str(sp.simplify(cs2.subs(k, 0)))
# HL part of omega^2
w2hl = sp.simplify(Bhl/A)
out['omega2_HL_part'] = str(sp.factor(w2hl))
w2hl_k = w2hl.subs(k, kap*a)
out['omega2_HL_UV_H_nonzero_leading'] = str(sp.simplify(sp.limit(w2hl_k/kap**6, kap, sp.oo)))
out['omega2_HL_UV_at_H0_leading_over_kappa^4'] = str(sp.simplify(sp.limit(w2hl_k.subs(H, 0)/kap**4, kap, sp.oo)))
rr = sp.Symbol('r', real=True)
lead_H0 = sp.simplify(sp.limit(w2hl_k.subs(H, 0)/kap**4, kap, sp.oo).subs(H1, rr*P))
out['same_with_Hdot=r*P'] = str(sp.factor(lead_H0))
out['same_at_r=-1/3'] = str(sp.simplify(lead_H0.subs(rr, -sp.Rational(1, 3))))
out['same_at_r=-1/3_minus_(32/3) P c6/M^4'] = str(sp.simplify(lead_H0.subs(rr, -sp.Rational(1, 3)) - sp.Rational(32, 3)*P*c6/Ms**4))
out['same_at_r=-1 (GR turnaround)'] = str(sp.simplify(lead_H0.subs(rr, -1)))
out['omega2_HL_IR_leading'] = str(sp.simplify(sp.series(w2hl_k, kap, 0, 5).removeO()))
out['omega2_HL_IR_at_H0_leading'] = str(sp.simplify(sp.series(w2hl_k.subs(H, 0), kap, 0, 5).removeO()))

# comparison with the D result (strings stored in D_cuscuton_bounce/d5_quadratic_action.json), AFTER the derivation
try:
    dj = json.load(open('../D_cuscuton_bounce/d5_quadratic_action.json'))
    loc = {s: sp.Symbol(s, real=True) for s in ['H', 'H1', 'H2', 'p', 'p1']}
    loc.update({'a': a, 'k': k})
    A_D = sp.sympify(dj['A'], locals=loc)
    cs2_D = sp.sympify(dj['cs2_general'], locals=loc)
    out['A_minus_A_from_D'] = str(sp.simplify(A - A_D))
    out['cs2_minus_cs2_from_D'] = str(sp.simplify(cs2 - cs2_D))
except Exception as e:      # the comparison is optional
    out['comparison_with_D'] = 'not done: ' + repr(e)

# UV scaling limit near H = 0: kappa -> infinity with h = kappa*H fixed. Used for the short-wave transfer problem.
hs = sp.Symbol('h', real=True)
cs2_scal = sp.simplify(sp.limit(cs2.subs(k, kap*a).subs(H, hs/kap), kap, sp.oo))
A_scal = sp.simplify(sp.limit((A/a**3).subs(k, kap*a).subs(H, hs/kap), kap, sp.oo))
out['UV_scaling_limit_cs2(h = kappa H)'] = str(sp.factor(cs2_scal))
out['UV_scaling_limit_A_over_a3'] = str(sp.factor(A_scal))

pickle.dump({'A': A, 'B0': B0, 'Bhl': Bhl, 'cs2': cs2, 'cs2_scal': cs2_scal, 'A_scal': A_scal},
            open(__file__.replace('y2_action_hl.py', 'y2_coeffs.pkl'), 'wb'))
out['notes'] = ['gauge: delta phi = 0 (unitary for the scalar phi), zeta = curvature perturbation on these slices',
                'lapse is non-projectable (depends on x); HL terms multiply N but are already second order, so the lapse and shift constraints do not change',
                'L = A zetadot^2 - B zeta^2 per Fourier mode, omega^2 = B/A']
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
