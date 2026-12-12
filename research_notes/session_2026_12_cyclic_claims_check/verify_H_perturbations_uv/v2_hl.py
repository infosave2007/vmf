#!/usr/bin/env python3
"""V2: Horava-Lifshitz terms. Own ADM quadratic action (typed independently; validated against the coefficients that
I derived by the covariant route in v1_covariant.py, via the builder's strings which were shown equal to mine).
Two variants of the preferred foliation for -sqrt(h) N [c4 R3^2/M^2 + c6 (grad R3)^2/M^4]:
  (P) slices phi = const (what the builder did: gauge delta phi = 0 and R3 of those slices)
  (C) slices chi = const (cuscuton as khronon; natural for 'cuscuton = IR limit of Horava gravity', Afshordi 0907.5201)
In the gauge delta phi = 0 the first-order curvature perturbation of the chi-slices is zeta_C = zeta - H y/chidot0, and since
R3 vanishes on the background, the quadratic HL term is exactly -a^3 cHL(kappa) zeta_C^2 with cHL = 16 kappa^4 (c4/M^2 + c6 kappa^2/M^4).
"""
import json, os
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
x, e = sp.symbols('x e', real=True)
k, a, mu, Ms = sp.symbols('k a mu M_s', positive=True)
c4, c6 = sp.symbols('c4 c6', real=True)
H, H1, H2, p, p1 = sp.symbols('H H1 H2 p p1', real=True)
Z, Zd, Al, Be, Y, Yd = sp.symbols('Z Zd Al Be Y Yd', real=True)
cd = sp.Symbol('cd', positive=True)
P = p**2/2
cd_val = (2*H1 + p**2)/mu**2
C, S = sp.cos(k*x), sp.sin(k*x)
ze, zed, al, y, yd = e*Z*C, e*Zd*C, e*Al*C, e*Y*C, e*Yd*C
Nx = sp.diff(e*Be*C, x)                 # N_x = d_x beta (lower index)
lap_be = sp.diff(e*Be*C, x, 2)
N = 1 + al
h = a**2*sp.exp(2*ze)                    # h_ij = h delta_ij
sqh = h**sp.Rational(3, 2)
zx, zxx = sp.diff(ze, x), sp.diff(ze, x, 2)
# 3D Ricci scalar of h delta_ij with h = a^2 exp(2 zeta(x)):  R = -(4 zeta_xx + 2 zeta_x^2)/h
R3 = -(4*zxx + 2*zx**2)/h
# extrinsic curvature K_ij = (hdot_ij - D_i N_j - D_j N_i)/(2N); Christoffel of conformally flat metric:
# Gamma^x_xx = zeta_x, Gamma^x_yy = -zeta_x, Gamma^y_xy = zeta_x
hd = 2*(H + zed)*h
Kxx = (hd - 2*(sp.diff(Nx, x) - zx*Nx))/(2*N)
Kyy = (hd - 2*(zx*Nx))/(2*N)            # D_y N_y = -Gamma^x_yy N_x = +zeta_x N_x
Kud = [Kxx/h, Kyy/h, Kyy/h]
KK = sum(q**2 for q in Kud) - sum(Kud)**2
# matter: delta phi = 0
chi_n = (cd + yd - (Nx/h)*sp.diff(y, x))/N
twoX = chi_n**2 - sp.diff(y, x)**2/h
W = 3*H**2 - P                           # V + U on the background
U1, U2 = 3*mu**2*H, 3*mu**2*H1/cd
Lg = sqh*N*(R3/2 + KK/2)
Lm = sqh*N*(p**2/(2*N**2) - W - U1*y - U2*y**2/2 - mu**2*sp.sqrt(twoX))
Lhl = -sqh*N*(c4*R3**2/Ms**2 + c6*sp.diff(R3, x)**2/(h*Ms**4))
L = Lg + Lm + Lhl


def avg(ex):
    return sp.integrate(sp.expand(ex), (x, 0, 2*sp.pi/k))*k/(2*sp.pi)


out = {}
L1 = sp.simplify(avg(sp.diff(L, e).subs(e, 0)))
out['first_order_average'] = str(L1)
L2 = sp.diff(L, e, 2).subs(e, 0)/2
L2 = sp.expand(2*sp.simplify(avg(sp.expand(sp.simplify(L2)))))
L2 = sp.expand(sp.simplify(L2.subs(cd, cd_val)))
Lhl2 = sp.simplify(L2 - L2.subs({c4: 0, c6: 0}))
kap = k/a
cHL = 16*kap**4*(c4/Ms**2 + c6*kap**2/Ms**4)
out['HL_quadratic_term_phi_slices'] = str(sp.factor(Lhl2))
out['HL_term_minus_(-a^3 cHL Z^2)'] = str(sp.simplify(Lhl2 + a**3*cHL*Z**2))
L20 = L2.subs({c4: 0, c6: 0})


def Dt(ex):
    return sp.diff(ex, a)*a*H + sp.diff(ex, H)*H1 + sp.diff(ex, H1)*H2 + sp.diff(ex, p)*p1


def reduce(Lq, variant):
    """Lq: quadratic Lagrangian in Z, Zd, Al, Be, Y, Yd (no HL); adds the HL term of the given variant; returns A, B, Ysol"""
    if variant == 'P':
        Lq = Lq - a**3*cHL*Z**2
    elif variant == 'C':
        Lq = Lq - a**3*cHL*(Z - H*Y/cd_val)**2
    sol = sp.solve([sp.diff(Lq, Al), sp.diff(Lq, Be)], [Al, Be], dict=True)[0]
    Lr = sp.expand(sp.simplify(Lq.subs(sol)))
    assert sp.simplify(sp.diff(Lr, Yd, 2)) == 0 and sp.simplify(sp.diff(Lr, Yd, Zd)) == 0
    cZ, cY = sp.simplify(sp.diff(Lr, Yd, Z)), sp.simplify(sp.diff(Lr, Yd, Y))
    Lr0 = sp.expand(Lr - cZ*Z*Yd - cY*Y*Yd)
    Lr1 = Lr0 - (Dt(cZ)*Z + cZ*Zd)*Y - Dt(cY)*Y**2/2
    ys = sp.solve(sp.diff(Lr1, Y), Y)[0]
    Lz = sp.simplify(Lr1.subs(Y, ys))
    A = sp.simplify(sp.diff(Lz, Zd, 2)/2)
    Cc = sp.simplify(sp.diff(Lz, Zd, Z))
    D = sp.simplify(sp.diff(Lz, Z, 2)/2)
    B = sp.simplify(-(D - Dt(Cc)/2))
    return A, B, sp.simplify(ys), sol


A0, B0, y0, sol0 = reduce(L20, None)
out['alpha_constraint_solution'] = str(sp.simplify(sol0[Al]))
bj = json.load(open(os.path.join(HERE, '..', 'H_perturbations_uv', 'y2_action_hl.json')))
loc = {'a': a, 'k': k, 'H': H, 'H1': H1, 'H2': H2, 'p': p, 'p1': p1}
A_b = sp.sympify(bj['A'], locals=loc); cs2_b = sp.sympify(bj['cs2_general'], locals=loc)
out['A0_minus_covariant_A'] = str(sp.simplify(A0 - A_b))
out['B0/A0_minus_covariant'] = str(sp.simplify(B0/A0 - cs2_b*k**2/a**2))
AP, BP, yP, _ = reduce(L20, 'P')
out['P_variant_A_minus_A0'] = str(sp.simplify(AP - A0))
out['P_variant_B_minus_B0_minus_a3cHL'] = str(sp.simplify(BP - B0 - a**3*cHL))
AC, BC, yC, _ = reduce(L20, 'C')
out['C_variant_A_minus_A0'] = str(sp.factor(sp.simplify(AC - A0)))
out['C_variant_A'] = str(sp.factor(AC))
out['C_variant_A_at_H=0_minus_A0'] = str(sp.simplify((AC - A0).subs(H, 0)))
out['C_variant_B_at_H=0_minus_(B0+a3cHL)'] = str(sp.simplify((BC - B0 - a**3*cHL).subs(H, 0)))
kp = sp.Symbol('kappa', positive=True)
ACk = sp.simplify(AC.subs(k, kp*a)); BCk = sp.simplify(BC.subs(k, kp*a))
out['C_variant_A_UV_limit_over_a3 (c6 != 0, H != 0)'] = str(sp.simplify(sp.limit(ACk/a**3, kp, sp.oo)))
out['P_variant_A_UV_limit_over_a3 (H != 0)'] = str(sp.simplify(sp.limit(A0.subs(k, kp*a)/a**3, kp, sp.oo)))
w2C = sp.simplify(BCk/ACk)
out['C_variant_omega2_UV_leading_over_kappa^6'] = str(sp.simplify(sp.limit(w2C/kp**6, kp, sp.oo)))
w2P = sp.simplify((BP/AP).subs(k, kp*a))
out['P_variant_omega2_UV_leading_over_kappa^6 (H != 0)'] = str(sp.simplify(sp.limit(w2P/kp**6, kp, sp.oo)))
out['P_variant_omega2_UV_at_H=0_leading_over_kappa^4'] = str(sp.factor(sp.simplify(sp.limit(w2P.subs(H, 0)/kp**4, kp, sp.oo))))
r = sp.Symbol('r', real=True)
lead = sp.limit(w2P.subs(H, 0)/kp**4, kp, sp.oo).subs(H1, r*P)
out['same_with_Hdot=rP'] = str(sp.factor(sp.simplify(lead)))
out['same_at_r=-1/3_over_(P c6/M^4)'] = str(sp.simplify(lead.subs(r, -sp.Rational(1, 3))/(P*c6/Ms**4)))
out['C_variant_omega2_UV_at_H=0_leading_over_kappa^4'] = str(sp.factor(sp.simplify(sp.limit(w2C.subs(H, 0)/kp**4, kp, sp.oo))))
out['C_variant_omega2_UV_leading_over_kappa^4 (H != 0)'] = str(sp.factor(sp.simplify(sp.limit(w2C/kp**4, kp, sp.oo))))
out['C_variant_omega2_UV_leading_over_kappa^2 (H != 0, c6 != 0)'] = str(sp.factor(sp.simplify(sp.limit(w2C/kp**2, kp, sp.oo))))
out['C_variant_omega2_UV_over_kappa^2_c6=0'] = str(sp.factor(sp.simplify(sp.limit(w2C.subs(c6, 0)/kp**2, kp, sp.oo))))
# sign of the kinetic coefficient in the C variant: numerical sample
import random
random.seed(7)
neg = 0; tot = 0; examples = []
for _ in range(4000):
    v = {a: 1, k: 10**random.uniform(-2, 3), H: random.choice([-1, 1])*10**random.uniform(-3, 1), p: 10**random.uniform(-1.5, 1), c4: 1, c6: 1, Ms: 10**random.uniform(-1, 2)}
    v[H1] = -random.uniform(0.0, 1.0)*v[p]**2/2          # -P < Hdot < 0  (cuscuton velocity > 0, NEC-respecting side)
    val = float(AC.subs(v)); val0 = float(A0.subs(v))
    tot += 1
    if val <= 0:
        neg += 1
        if len(examples) < 3: examples.append({str(q): float(w) for q, w in v.items()})
out['C_variant_A_negative_fraction_random_sample'] = [neg, tot]
out['C_variant_negative_examples'] = examples
json.dump(out, open(os.path.join(HERE, 'v2_hl.json'), 'w'), indent=1)
for kq, vq in out.items():
    print(kq, ':', str(vq)[:400])
