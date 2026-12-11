"""Candidate A, step 1: FLRW bounce of mimetic limiting-curvature gravity.

Units: M^2 = 1/(8 pi G) = 1, c = 1. Signature (-+++).
S = int sqrt(-g)[R/2 + lam (g^{mn} d_m phi d_n phi + 1) + f(box phi)] + S_matter.
Minisuperspace: ds^2 = -N^2 dt^2 + a^2 dx^2, phi(t).
"""
import json
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

t = sp.symbols('t')
N = sp.Function('N')(t)
a = sp.Function('a')(t)
ph = sp.Function('phi')(t)
lam = sp.Function('lam')(t)
f = sp.Function('f')
rho = sp.Function('rho')  # matter density as function of a

chi = -sp.diff(a**3 * sp.diff(ph, t) / N, t) / (N * a**3)       # box phi (-+++)
L = (-3 * a * sp.diff(a, t)**2 / N                                 # sqrt(-g) R/2 after IBP
     + N * a**3 * lam * (1 - sp.diff(ph, t)**2 / N**2)
     + N * a**3 * f(chi)
     - N * a**3 * rho(a))

from sympy.calculus.euler import euler_equations
eqs = euler_equations(L, [N, a, ph, lam], t)
subs_gauge = {}


def gauge(e):
    e = e.lhs - e.rhs
    e = e.subs(N, 1).doit()
    e = e.subs(ph, t).doit()
    return sp.simplify(e)


eN, ea, eph, elam = [gauge(e) for e in eqs]
H = sp.Function('H')(t)
# express a-equation through H: a' = a H
def toH(e):
    e = e.subs(sp.Derivative(a, (t, 3)), sp.diff(a * (sp.diff(H, t) + H**2), t))
    e = e.subs(sp.Derivative(a, (t, 2)), a * (sp.diff(H, t) + H**2))
    e = e.subs(sp.Derivative(a, t), a * H)
    e = e.subs(sp.Derivative(a * H, t), a * (sp.diff(H, t) + H**2))
    return sp.simplify(e.doit())

ea_H = toH(ea)
# Expected: a-eq / (-3 a^2) ... compare with 2H' + 3H^2 + p_m + p_f = 0,
# p_f = f - chi f' + f'' chi' with chi = box phi = -3H  (equivalently F(K) - K F' - F'' K', K = 3H)
X = sp.symbols('X')
chiH = -3 * H
fp = sp.Subs(sp.Derivative(f(X), X), X, chiH).doit()
fpp = sp.Subs(sp.Derivative(f(X), X, 2), X, chiH).doit()
p_f = f(chiH) - chiH * fp + fpp * sp.diff(chiH, t)
p_m = -rho(a) - a * sp.Derivative(rho(a), a) / 3
expected = 2 * sp.diff(H, t) + 3 * H**2 + p_m + p_f
ratio = sp.simplify(ea_H / expected)

# ---- closed form F and the bounce law, psi parametrisation ----
psi, x, rc, Km = sp.symbols('psi x rho_c K_m', positive=True)
s = sp.sin(psi)
F_psi = rc / 2 * (1 + s**2 / 2 - sp.cos(psi) - psi * s)
# F as function of chi=K_m sin psi: dF/dchi = (dF/dpsi)/(K_m cos psi)
Fp = sp.simplify(sp.diff(F_psi, psi) / (Km * sp.cos(psi)))
Fpp = sp.simplify(sp.diff(Fp, psi) / (Km * sp.cos(psi)))
rho_f = sp.simplify(Km * s * Fp - F_psi)          # effective density chi F' - F
# Friedmann: 3H^2 = rho_m + rho_f, chi=3|H| -> 3H^2 = chi^2/3 = K_m^2 s^2/3, with rho_c = (4/3) K_m^2
law = {}
rho_m = sp.simplify((Km**2 * s**2 / 3 - rho_f).subs(rc, sp.Rational(4, 3) * Km**2))
xm = sp.simplify(rho_m / (sp.Rational(4, 3) * Km**2))
law['rho_f_over_rho_c'] = str(sp.simplify(rho_f / rc))
law['F_prime'] = str(Fp)
law['F_second'] = str(Fpp)
law['x_of_psi'] = str(xm)     # expect (1 - cos psi)/2
# check law H^2 = rho(1-x)/3 with x=(1-cos)/2 on whole circle
H2 = Km**2 * s**2 / 9
chk = sp.simplify(H2 - (sp.Rational(4, 3) * Km**2 * xm) * (1 - xm) / 3)
law['H2_minus_law'] = str(chk)
# branch ambiguity: F(psi+2pi) - F(psi) expressed through chi
dF = sp.simplify(F_psi.subs(psi, psi + 2 * sp.pi) - F_psi)
law['F_branch_jump'] = str(dF) + '  (= -pi rho_c chi/K_m: a multiple of box phi, total derivative)'

# ---- numerical bounce: radiation + mimetic dust, psi variable ----
# Use exact system: chi = 3H (expanding positive) = K sin psi. Equation of psi from a-equation:
# 2H' + 3H^2 + p_m + p_f = 0, p_f = F - chi F' - F'' chi'.  chi' = K cos psi psi'.
# F'' chi' = (2/3)K (1 - 1/cos psi) K cos psi psi' /K ... derive numerically with sympy lambdify.
Kv = 1.0
rcv = 4.0 / 3.0
Fn = sp.lambdify(psi, F_psi.subs({rc: rcv}), 'numpy')
Fpn = sp.lambdify(psi, Fp.subs({rc: rcv, Km: Kv}), 'numpy')
c1 = sp.simplify((Fpp * Km * sp.cos(psi)).subs({rc: rcv, Km: Kv}))  # F'' * dchi/dpsi
c1n = sp.lambdify(psi, c1, 'numpy')


def rhs(tt, y, rr0, d0):
    # y = [ln a, psi]
    lna, ps = y
    a_ = np.exp(lna)
    Hh = Kv * np.sin(ps) / 3.0
    p_m = rr0 / 3.0 / a_**4
    chi_ = Kv * np.sin(ps)
    # 2H' + 3H^2 + p_m + F - chi F' - c1 psi' = 0, H' = (K/3) cos psi psi'
    # -> psi' (2K cos/3 - c1) = -(3H^2 + p_m + F - chi F')
    num = -(3 * Hh**2 + p_m + Fn(ps) - chi_ * Fpn(ps))
    den = 2 * Kv * np.cos(ps) / 3.0 - c1n(ps)
    return [Hh, num / den]


coef = sp.simplify(2 * Km * sp.cos(psi) / 3 - Fpp * Km * sp.cos(psi)).subs(rc, sp.Rational(4, 3) * Km**2)
law['psi_dot_coefficient'] = str(sp.simplify(coef))   # expect 2K/3, never zero

results = {}
for label, (rr0, d0) in {'radiation_only': (1.0, 0.0)}.items():
    # start contracting at x0 = 1e-4: rho = rr0/a^4 ; choose a0
    x0 = 1e-4
    a0 = (rr0 / (rcv * x0))**0.25
    ps0 = -np.arccos(1 - 2 * x0)   # contracting: sin<0, sheet 1
    sol = solve_ivp(rhs, [0, 400.0], [np.log(a0), ps0], args=(rr0, d0), rtol=1e-12, atol=1e-14,
                    dense_output=True, max_step=0.05)
    lna, ps = sol.y
    rho_t = rr0 / np.exp(4 * lna)
    Hh = Kv * np.sin(ps) / 3
    xx = rho_t / rcv
    resid = Hh**2 - rho_t * (1 - xx) / 3
    results[label] = {
        'x_max': float(xx.max()), 'a_min': float(np.exp(lna).min()),
        'max_rel_residual_H2_law': float(np.max(np.abs(resid)) / (rcv / 12)),
        'psi_final_over_pi': float(ps[-1] / np.pi),
        'x_final': float(xx[-1]),
        'H_sign_change': bool(Hh[0] < 0 and Hh[-1] > 0),
    }

# ---- quadratic action for zeta (unitary gauge, delta N = 0) ----
z, zd, ps_, k, aa, Hs, B, fp0, f0, fdot = sp.symbols('zeta zetadot psi_shift k a H B fp f0 fdot')
# L2 (derived in report) = a^3[-3 zd^2 + B/2 (3 zd + k^2 psi/a^2)^2] - 2 a k^2 zd psi + a k^2 z^2
L2 = aa**3 * (-3 * zd**2 + B / 2 * (3 * zd + k**2 * ps_ / aa**2)**2) - 2 * aa * k**2 * zd * ps_ + aa * k**2 * z**2
sol_psi = sp.solve(sp.diff(L2, ps_), ps_)[0]
L2r = sp.simplify(L2.subs(ps_, sol_psi))
A_kin = sp.simplify(sp.diff(L2r, zd, 2) / 2 / aa**3)
G_grad = sp.simplify(-sp.diff(L2r, z, 2) / 2 / (aa * k**2))  # L = a^3 A zd^2 - a k^2 G z^2
cs2 = sp.simplify(G_grad / A_kin)
B_psi = sp.simplify((Fpp).subs(rc, sp.Rational(4, 3) * Km**2))   # B = F''/M^2
A_psi = sp.simplify(A_kin.subs(B, B_psi))
cs2_psi = sp.simplify(cs2.subs(B, B_psi))
stab = {
    'A_of_B': str(A_kin), 'G_of_B': str(G_grad), 'cs2_of_B': str(cs2),
    'B_of_psi': str(B_psi), 'A_of_psi': str(A_psi), 'cs2_of_psi': str(cs2_psi),
    'cs2_of_x': str(sp.simplify(cs2_psi.subs(sp.cos(psi), 1 - 2 * x))),
    'A_of_x': str(sp.simplify(A_psi.subs(sp.cos(psi), 1 - 2 * x))),
    'no_go': 'L = a^3 A zd^2 - a k^2 G z^2 with G = -1 fixed by sqrt(h) R3 at delta N = 0: A>0 => c_s^2<0, A<0 => ghost, for every B.'
}

# ---- numbers ----
rho_c_MeV4 = 1.4292e11
g_star = 10.75
rho_1MeV = np.pi**2 / 30 * g_star * 1.0**4
x_bbn = rho_1MeV / rho_c_MeV4
# today's x: rho_crit0 in MeV^4 (h=0.674)
rho_crit0 = 8.0992e-11 * 0.674**2 * 1e-36  # 8.0992e-11 h^2 eV^4 -> MeV^4 (1 eV^4 = 1e-24 MeV^4)
rho_crit0 = 8.0992e-11 * 0.674**2 * 1e-24
x0 = rho_crit0 / rho_c_MeV4
nums = {
    'x_BBN_T1MeV': x_bbn, 'dH_over_H_BBN': x_bbn / 2,
    'x_today': x0, 'cs2_today': -2 * x0 / 3, 'abs_cs_today': np.sqrt(2 * x0 / 3),
    'Gamma_over_H_at_cutoff_K_max_low_density': np.sqrt(1.5),
    'cs2_at_bounce': -2.0 / 3, 'A_at_bounce': 1.5,
}
# growth through the bounce for k_phys = K_max cutoff mode, radiation: N = int Gamma dt, Gamma^2 = rho/2
# N between x = x1 contracting and x1 expanding: dN = sqrt(3/(2(1-x))) |dln a|, dln a = dx/(4x)
from scipy.integrate import quad
def efolds_bounce(x1):
    val, _ = quad(lambda xx: np.sqrt(1.5 / (1 - xx)) / (4 * xx), x1, 1, limit=200)
    return 2 * val
nums['growth_efolds_cutoff_mode_x_from_0.1_through_bounce'] = efolds_bounce(0.1)
nums['growth_efolds_cutoff_mode_x_from_0.5_through_bounce'] = efolds_bounce(0.5)
# without cutoff: rate |c_s| k unbounded. Example: k_phys = 1/fm today
fm_per_km = 1e18
nums['efold_time_today_k_1_per_m_s'] = 1.0 / (np.sqrt(2 * x0 / 3) * 2.998e8 / 1.0)
nums['efold_time_today_k_1_per_fm_s'] = 1.0 / (np.sqrt(2 * x0 / 3) * 2.998e8 / 1e-15)

out = {'a_equation_over_expected': str(ratio), 'N_equation': str(eN), 'phi_equation': str(eph),
       'law': law, 'numeric_bounce': results, 'stability': stab, 'numbers': nums}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
