"""Candidate C, M1+M2: gated mimetic limiting-curvature sector, symbolic part.

Units M^2 = 1/(8 pi G) = 1, c = 1, signature (-+++).
S = int sqrt(-g)[R/2 + lam(g^{mn} d phi d phi + 1) + f(box phi, t) - rho_m], where the explicit t
dependence of f stands for the gate g(W(t)) (W is adiabatic and enters only through g).
Placements:  P_amp  f = g F(chi);   P_scale f = (rho_c/g) Phi(sqrt(g) chi/K).
Own code. Writes c1_symbolic.json.
"""
import json
import sympy as sp
from sympy.calculus.euler import euler_equations

t = sp.symbols('t')
N, a, ph, lam = [sp.Function(n)(t) for n in ('N', 'a', 'phi', 'lam')]
G = sp.Function('G')(t)          # generic explicit time dependence of f
f = sp.Function('f')
rho = sp.Function('rho')
chi = -sp.diff(a**3 * sp.diff(ph, t) / N, t) / (N * a**3)
L = (-3 * a * sp.diff(a, t)**2 / N + N * a**3 * lam * (1 - sp.diff(ph, t)**2 / N**2)
     + N * a**3 * f(chi, G) - N * a**3 * rho(a))
eqs = euler_equations(L, [N, a, ph, lam], t)
out = {}

# Ostrogradsky momentum of phi (phi is cyclic): P = dL/dphi' - d/dt dL/dphi''
phd, phdd = sp.symbols('phd phdd')
Ls = L.subs(sp.Derivative(ph, (t, 2)), phdd).subs(sp.Derivative(ph, t), phd)
P = sp.diff(Ls, phd) - sp.diff(sp.diff(Ls, phdd).subs({phd: sp.diff(ph, t), phdd: sp.diff(ph, t, 2)}), t)
P = P.subs({phd: sp.diff(ph, t), phdd: sp.diff(ph, t, 2)})


def gauge(e):
    e = e.subs(N, 1).doit().subs(ph, t).doit()
    return sp.simplify(e)


Pg = gauge(P)
eN = gauge(eqs[0].lhs - eqs[0].rhs)
C = sp.symbols('C')
lam_sol = sp.solve(sp.Eq(Pg, C), lam)[0]
fried = sp.simplify((eN.subs(lam, lam_sol)) / a**3)
# express through H; chi = -3H
H = sp.Function('H')(t)
X, Y = sp.symbols('X Y')
fr = fried.subs(sp.Derivative(a, (t, 2)), a * (sp.diff(H, t) + H**2)).subs(sp.Derivative(a, t), a * H)
fr = sp.simplify(fr.doit())
out['friedmann_with_explicit_t_dependence'] = str(fr)
# Check: no dG/dt term appears in the Friedmann constraint
out['friedmann_contains_dG_dt'] = bool(fr.has(sp.Derivative(G, t)))

# ---------- closed form along psi:  rho_m(psi; g) for the two placements ----------
psi, g, rc, Km, s = sp.symbols('psi g rho_c K_m s', positive=True)
Phi = lambda y_psi: sp.Rational(1, 2) * (1 + sp.sin(y_psi)**2 / 2 - sp.cos(y_psi) - y_psi * sp.sin(y_psi))
# effective density of a CM sector with amplitude A and scale Kx: rho_F = chi F' - F,
# for F = A Phi(chi/Kx), chi = Kx sin psi: rho_F = A[(sin psi) Phi'(psi)/cos psi - Phi]
def rhoF(A):
    ph_ = Phi(psi)
    dPhi_dy = sp.diff(ph_, psi) / sp.cos(psi)
    return sp.simplify(A * (sp.sin(psi) * dPhi_dy - ph_))

# Amplitude: A = g rho_c, Kx = K_m; 3H^2 = chi^2/3 = K_m^2 sin^2/3 = rho_c sin^2 /4
rho_amp = sp.simplify(rc * sp.sin(psi)**2 / 4 - rhoF(g * rc))
# Scale: A = rho_c/g, Kx = K_m/sqrt(g): 3H^2 = (rho_c/g) sin^2/4
rho_scl = sp.simplify(rc / g * sp.sin(psi)**2 / 4 - rhoF(rc / g))
out['rho_m_over_rho_c_amp'] = str(sp.simplify(rho_amp / rc))
out['rho_m_over_rho_c_scale'] = str(sp.simplify(rho_scl / rc))
d_amp = sp.simplify(sp.diff(rho_amp / rc, psi))
out['d_rho_amp_dpsi'] = str(sp.factor(d_amp))
gs = sp.symbols('g_s', positive=True)
out['amp_fold_cos_psi'] = '-g/(1-g)  (exists for g<1/2)'
fold_val = sp.simplify((rho_amp / rc).subs(sp.cos(psi), -g / (1 - g)).subs(sp.sin(psi)**2, 1 - g**2 / (1 - g)**2))
out['amp_rho_max_over_rho_c_g_lt_half'] = str(sp.simplify(fold_val))
out['amp_rho_at_psi_pi'] = str(sp.simplify((rho_amp / rc).subs(psi, sp.pi)))
out['scale_rho_at_psi_pi'] = str(sp.simplify((rho_scl / rc).subs(psi, sp.pi)))
out['scale_law_check_H2_minus_rho(1-g rho/rho_c)/3'] = str(sp.simplify(
    (rc / g * sp.sin(psi)**2 / 12) - (rho_scl / 3) * (1 - g * rho_scl / rc)))

# general family F = g^a rho_c Phi(g^b s): equivalent to amplitude G = g^(1-2b)... wait a = 1-4b
b_ = sp.symbols('b', real=True)
out['family'] = ('F = rho_c g^a Phi(g^b K/K_m), leading order -rho_c g^(a+4b) s^4/48; demanding g^1 at leading '
                 'order gives a = 1-4b; relative to rho_c\' = rho_c g^(-2b) the amplitude is G = g^(1-2b). '
                 'Fold-free for all g in (0,1) iff G >= 1/2 for all g -> b >= 1/2; b = 1/2 is the only member '
                 'that keeps the exact LQC law H^2 = rho(1 - rho/rho_c_eff)/3 (G = 1).')

# ---------- psi-dot coefficient from the a-equation, amplitude placement, constant g ----------
# derived in candidate A for g=1: 2K/3 - F'' K cos psi; with F -> g F: (2K/3)[(1-g) cos psi + g]
Fpp = rc * (1 - 1 / sp.cos(psi)) / (2 * Km**2)
coef_amp = sp.simplify((2 * Km * sp.cos(psi) / 3 - g * Fpp * Km * sp.cos(psi)).subs(rc, sp.Rational(4, 3) * Km**2))
out['psi_dot_coefficient_amp'] = str(sp.factor(coef_amp))

# ---------- W equation: force of the gated term ----------
U0, Up, Upp = sp.symbols('U0 Uprime Usecond')
y = sp.sin(psi)
# Amplitude: V_W = U - (U/U0) F  -> dV/dW = U'(1 - F/rho_c) with F/rho_c = Phi(psi)
Sigma_amp = 1 - Phi(psi)
# Scale: F_g = (rho_c/g) Phi(y), y = sqrt(g) s fixed s ; dF_g/dg = (rho_c/g^2)[y Phi'(y)/2 - Phi(y)]
gg, ss = sp.symbols('gg ss', positive=True)
yy = sp.symbols('yy', positive=True)
Phi_y = sp.Rational(1, 2) * (1 + yy**2 / 2 - sp.sqrt(1 - yy**2) - yy * sp.asin(yy))
dPhi = sp.diff(Phi_y, yy)
D_y = sp.simplify(yy * dPhi / 2 - Phi_y)
D_psi = sp.simplify(-(1 - sp.cos(psi)) / 2 + psi * sp.sin(psi) / 4)
chk = sp.simplify(D_y.subs(yy, sp.sin(psi)) - D_psi.subs(psi, psi))  # valid on sheet 1 (psi<pi/2)
out['D_psi_def'] = 'dF_g/dg = (rho_c/g^2) D(psi), D(psi) = -(1-cos psi)/2 + psi sin psi/4'
out['D_check_sheet1'] = str(sp.simplify(chk.subs(psi, sp.Rational(1, 3))).evalf())
out['Sigma_amp'] = str(Sigma_amp)
out['Sigma_scale'] = '1 - D(psi)/g^2  (V_W = U - F_g, dV/dW = U\' [1 - (dF_g/dg)/U0])'
out['D_series_small_psi'] = str(sp.series(D_psi, psi, 0, 6))
out['D_at_pi'] = str(D_psi.subs(psi, sp.pi))
out['Phi_at_pi'] = str(sp.simplify(Phi(sp.pi)))
out['W0_is_stationary'] = 'both placements: dV/dW = U\'(W) * Sigma(psi) (+ thermal/baryon forces); U\'(W0)=0 so W=W0 is an exact solution for every K'
out['W_mass_vacuum_scale'] = 'm_W^2 = U\'\'(W0)[1 + s^4/48 + O(g)] > 0 for all real s (polynomial at g = 0)'
out['W_mass_vacuum_amp'] = 'm_W^2 = U\'\'(W0)[1 - Phi(s)] ; Phi undefined (complex) for |s|>1 when g=0 (no constraint on K in vacuum)'

# ---------- quadratic action coefficient for gated placements (mimetic no-go, cf. candidate A) ----------
B = sp.symbols('B')
A_kin = 3 - 2 / B
cs2 = -B / (3 * B - 2)
B_amp = g * (sp.Rational(2, 3) - sp.Rational(2, 3) / sp.cos(psi))
out['cs2_amp'] = str(sp.simplify(cs2.subs(B, B_amp)))
out['A_amp'] = str(sp.simplify(A_kin.subs(B, B_amp)))
out['cs2_scale'] = 'cos(psi_eff)/3 - 1/3 = -(2/3) g rho/rho_c   (B = 2/3 - 2/(3 cos psi_eff))'
out['no_go'] = 'G = -1 is fixed by sqrt(h) R3 at delta N = 0 for any f(chi,t): A>0 => c_s^2<0, A<0 => ghost.'

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
