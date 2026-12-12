#!/usr/bin/env python3
"""D5a: quadratic action for the single scalar mode of cuscuton + canonical scalar, derived from the ADM action.

Gauge: delta phi = 0 (uniform matter-field slices), h_ij = a^2 e^{2 zeta} delta_ij, N = 1 + alpha, N_i = d_i beta,
chi = chi0(t) + y. M_Pl = 1, signature (-,+,+,+), L_chi = -mu^2 sqrt(X) - U(chi), chidot0 > 0.
Perturbations are taken as amplitude(t) * cos(k x); the x-average of the O(eps^2) Lagrangian density gives 1/2 of
the Fourier quadratic form, so the result is multiplied by 2 (real-space normalisation S = int a^3 eps [zetadot^2 - ...] in GR).
The background is NOT assumed to have V = 0: phiddot is an independent symbol.
"""
import json
import pickle
import random
import sympy as sp

x, k, eps = sp.symbols('x k epsilon', positive=True)
a, mu = sp.symbols('a mu', positive=True)
H, H1, H2, H3, p, p1, p2 = sp.symbols('H H1 H2 H3 p p1 p2', real=True)   # H, Hdot, Hddot, Hdddot, phidot, phiddot, phidddot
Z, Zd, Al, Be, Y, Yd = sp.symbols('Z Zd Al Be Y Yd', real=True)

# background relations (d1_background.py): W = V + U = 3H^2 - p^2/2 ; mu^2 chidot = 2 Hdot + p^2 ; U' = 3 mu^2 H ; U'' = 3 mu^2 Hdot/chidot
W = 3*H**2 - p**2/2
cd0 = sp.Symbol('chidot0', positive=True)      # positive branch; replaced by (2 Hdot + p^2)/mu^2 after the expansion
cd0_expr = (2*H1 + p**2)/mu**2
U1 = 3*mu**2*H
U2 = 3*mu**2*H1/cd0

cx = sp.cos(k*x)
psi = eps*Z*cx; psid = eps*Zd*cx
al = eps*Al*cx; be = eps*Be*cx
y = eps*Y*cx; yd = eps*Yd*cx
psi_x = sp.diff(psi, x); psi_xx = sp.diff(psi, x, 2)
be_x = sp.diff(be, x); be_xx = sp.diff(be, x, 2)
y_x = sp.diff(y, x)

N = 1 + al
sqh = a**3*sp.exp(3*psi)
R3 = -2*sp.exp(-2*psi)/a**2*(2*psi_xx + psi_x**2)
Exx = (H + psid) - sp.exp(-2*psi)*(be_xx - psi_x*be_x)/a**2
Eyy = (H + psid) - sp.exp(-2*psi)*(psi_x*be_x)/a**2
EE = Exx**2 + 2*Eyy**2 - (Exx + 2*Eyy)**2
Nx_up = sp.exp(-2*psi)*be_x/a**2
X = (cd0 + yd - Nx_up*y_x)**2/N**2 - sp.exp(-2*psi)*y_x**2/a**2
Lden = sqh*(N*R3/2 + EE/(2*N) + p**2/(2*N) - N*(W + U1*y + U2*y**2/2)) - mu**2*N*sqh*sp.sqrt(X)

# order eps^0 and eps^1 checks
L0 = sp.simplify(Lden.subs(eps, 0))
L1 = sp.diff(Lden, eps).subs(eps, 0)
L1 = sp.simplify(L1)
# first order must be a total derivative / vanish on the background after x-average: it is proportional to cos(kx)
L1avg = sp.simplify(sp.integrate(L1, (x, 0, 2*sp.pi/k))*k/(2*sp.pi))
L2 = sp.diff(Lden, eps, 2).subs(eps, 0)/2
L2 = sp.expand(sp.simplify(L2, rational=True))
L2avg = sp.integrate(sp.expand(L2), (x, 0, 2*sp.pi/k))*k/(2*sp.pi)
L2avg = sp.expand(2*sp.simplify(L2avg))
L2avg = sp.expand(sp.simplify(L2avg.subs(cd0, cd0_expr)))
L0 = sp.simplify(L0.subs(cd0, cd0_expr))

# constraints
dA = sp.diff(L2avg, Al); dB = sp.diff(L2avg, Be)

solc = sp.solve([dA, dB], [Al, Be], dict=True)[0]
Lr = sp.simplify(L2avg.subs(solc))
Lr = sp.expand(Lr)
assert sp.diff(Lr, Yd, 2) == 0
assert sp.simplify(sp.diff(Lr, Yd, Zd)) == 0

def Dt(e):
    """time derivative of a background coefficient"""
    return (sp.diff(e, a)*a*H + sp.diff(e, H)*H1 + sp.diff(e, H1)*H2 + sp.diff(e, H2)*H3
            + sp.diff(e, p)*p1 + sp.diff(e, p1)*p2)

cZ = sp.simplify(sp.diff(Lr, Yd, Z))           # term cZ * Z * Yd
cY = sp.simplify(sp.diff(Lr, Yd, Y))           # term cY * Y * Yd  -> -(1/2) d(cY)/dt Y^2
Lr0 = sp.expand(Lr - cZ*Z*Yd - cY*Y*Yd)
assert sp.simplify(sp.diff(Lr0, Yd)) == 0
Lr1 = Lr0 - (Dt(cZ)*Z + cZ*Zd)*Y - sp.Rational(1, 2)*Dt(cY)*Y**2
ysol = sp.solve(sp.diff(Lr1, Y), Y)[0]
Lz = sp.simplify(Lr1.subs(Y, ysol))
Acoef = sp.simplify(sp.diff(Lz, Zd, 2)/2)
Ccoef = sp.simplify(sp.diff(Lz, Zd, Z))
Dcoef = sp.simplify(sp.diff(Lz, Z, 2)/2)
Bcoef = sp.simplify(-(Dcoef - Dt(Ccoef)/2))   # L = A Zd^2 - B Z^2
out = {'L0': str(L0), 'L1_xavg': str(L1avg), 'L2_before_constraints': str(L2avg),
       'alpha_solution': str(sp.simplify(solc[Al])), 'delta_chi_solution': str(sp.simplify(ysol))}

kap = k/a
P = p**2/2
A_lit = a**3*P*(kap**2 + 3*P)/(kap**2*H**2 + P*(3*H**2 + P + H1))        # a z^2/2 of Boruah et al (2018) eq. (z2), Quintin-Yoshida (2020)
out['A_minus_A_lit'] = str(sp.simplify(Acoef - A_lit))
out['A'] = str(sp.factor(Acoef))
# literature sound speed (derived there for a free scalar, V = 0)
B1 = P*(12*H**2 + 3*H1 + P) + 2*H1**2 + H*H2
B2 = P**2*(15*H**2 - P + H1) - P*(12*H**2*H1 - 2*H1**2 + 3*H*H2)
A1 = P*(6*H**2 + H1 + P)
A2 = 3*P**2*(3*H**2 + H1 + P)
cs2_boruah = (kap**4*H**2 + kap**2*B1 + B2)/(kap**4*H**2 + kap**2*A1 + A2)
B1q = P*(12*H**2 + 3*H1 + P) + 2*H1**2 - H*H2
B2q = P**2*(15*H**2 + H1 - P) - P*(12*H**2*H1 - 2*H1**2 + 3*H*H2)
cs2_qy = (kap**4*H**2 + kap**2*B1q + B2q)/(kap**4*H**2 + kap**2*A1 + A2)
cs2_mine = sp.simplify(Bcoef*a**2/(Acoef*k**2))
out['cs2_depends_on'] = sorted(str(s_) for s_ in cs2_mine.free_symbols)
free = {p1: -3*H*p}                                        # V = 0
out['cs2_mine_minus_QY_free_scalar'] = str(sp.simplify(cs2_mine.subs(free) - cs2_qy))
out['cs2_mine_minus_Boruah_as_printed_free_scalar'] = str(sp.simplify(cs2_mine.subs(free) - cs2_boruah) == 0)
# general V: is the literature formula still valid when written with H, Hdot, Hddot, P ?
random.seed(11)
vals = []
for _ in range(5):
    sub = {a: random.uniform(.5, 2), H: random.uniform(-1, 1), H1: random.uniform(-.3, 1), H2: random.uniform(-1, 1), p: random.uniform(.5, 2),
           p1: random.uniform(-2, 2), k: random.uniform(.1, 5), mu: random.uniform(.5, 2)}
    vals.append([float(cs2_mine.subs(sub)), float(cs2_qy.subs(sub))])
out['general_V_numeric_mine_vs_QY_formula'] = vals
cs2_num, cs2_den = sp.fraction(sp.together(cs2_mine))
out['cs2_general'] = str(sp.factor(cs2_mine))
# limits
out['cs2_UV_limit_H_nonzero'] = str(sp.limit(cs2_mine, k, sp.oo))
out['cs2_UV_limit_at_H=0'] = str(sp.simplify(sp.limit(cs2_mine.subs(H, 0), k, sp.oo)))
out['cs2_IR_limit_general'] = str(sp.simplify(cs2_mine.subs(k, 0)))
out['cs2_IR_limit_at_H=0'] = str(sp.simplify(cs2_mine.subs(k, 0).subs(H, 0)))
out['A_IR_limit'] = str(sp.simplify(Acoef.subs(k, 0)))
out['A_at_H=0'] = str(sp.simplify(Acoef.subs(H, 0)))
out['A_UV_limit_over_a^3'] = str(sp.limit(Acoef/a**3, k, sp.oo))
out['ghost_denominator'] = 'k^2 H^2/a^2 + P (3H^2 + P + Hdot), with P + Hdot = mu^2 chidot/2 > 0'
out['B'] = str(sp.factor(Bcoef))
pickle.dump({'A': Acoef, 'B': Bcoef, 'cs2': cs2_mine}, open('d5_coeffs.pkl', 'wb'))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
