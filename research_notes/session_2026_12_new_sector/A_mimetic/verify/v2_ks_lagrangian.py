"""Verifier, C2: Kantowski-Sachs interior from the reduced Lagrangian (different method from the builder's fluid-stress
equations). ds^2 = -dT^2 + a^2 dr^2 + b^2 dOmega^2, phi = T (N = 1 forced). M = 1, km units.

L = (a - 2 a' b b' - a b'^2) + a b^2 F(chi),  chi = box phi = -(a'/a + 2 b'/b)
Euler-Lagrange for a and b, plus chi = K sin psi (Riemann-surface parametrisation, F' = rho_c/(2K)(sin psi - psi)).
Unknowns per step: a'', b'', psi'. Noether energy E = a' L_a' + b' L_b' - L conserved (= 0 for GR data, no dust).
Integrator: DOP853 (builder used LSODA). Started at r = 0.75 r_s (chi = 0) with exact GR data, as the builder;
also a second start at r = 0.9 r_s, where chi != 0 (GR data then violate E = 0 only by chi F' - F, monitored).
"""
import json, sys, numpy as np, sympy as sp
from scipy.integrate import solve_ivp, quad

T = sp.symbols('T')
a, b, ps = [sp.Function(n)(T) for n in ('a', 'b', 'psi')]
ad, bd = sp.diff(a, T), sp.diff(b, T)
K, rc = sp.symbols('K rho_c', positive=True)
Fv, Fpv = sp.symbols('Fv Fpv')                     # F and F' as placeholders
chi = -(ad / a + 2 * bd / b)
L0 = a - 2 * ad * b * bd - a * bd**2
# derivatives of a b^2 F(chi) with respect to a, b, a', b' (chain rule with F'(chi) = Fpv)
LF = a * b**2 * Fv
def dLF(var):
    return sp.diff(a * b**2, var) * Fv + a * b**2 * Fpv * sp.diff(chi, var)
La_d = sp.diff(L0, ad) + dLF(ad)
Lb_d = sp.diff(L0, bd) + dLF(bd)
La = sp.diff(L0, a) + dLF(a)
Lb = sp.diff(L0, b) + dLF(b)
Fpsi = rc / 2 * (1 + sp.sin(ps)**2 / 2 - sp.cos(ps) - ps * sp.sin(ps))
Fp_psi = rc / (2 * K) * (sp.sin(ps) - ps)
sub = {Fv: Fpsi, Fpv: Fp_psi}
eqA = sp.diff(La_d.subs(sub), T) - La.subs(sub)
eqB = sp.diff(Lb_d.subs(sub), T) - Lb.subs(sub)
eqC = sp.diff(chi - K * sp.sin(ps), T)
A2, B2, P1 = sp.symbols('A2 B2 P1'); a_, b_, ad_, bd_, p_ = sp.symbols('a_ b_ ad_ bd_ p_')
rep2 = {sp.Derivative(a, (T, 2)): A2, sp.Derivative(b, (T, 2)): B2, sp.Derivative(ps, T): P1}
rep1 = {sp.Derivative(a, T): ad_, sp.Derivative(b, T): bd_}
rep0 = {a: a_, b: b_, ps: p_}
def clean(e): return e.subs(rep2).subs(rep1).subs(rep0)
eqs = [clean(e) for e in (eqA, eqB, eqC)]
solv = sp.solve(eqs, [A2, B2, P1], dict=True)[0]
E = sp.simplify(clean(ad * La_d.subs(sub) + bd * Lb_d.subs(sub) - (L0 + LF).subs(sub)))
ell = 2.2017; Kn = 1.5 / ell; rcn = 4 / 3 * Kn**2
fA = sp.lambdify((a_, b_, ad_, bd_, p_), solv[A2].subs({K: Kn, rc: rcn}), 'numpy')
fB = sp.lambdify((a_, b_, ad_, bd_, p_), solv[B2].subs({K: Kn, rc: rcn}), 'numpy')
fP = sp.lambdify((a_, b_, ad_, bd_, p_), solv[P1].subs({K: Kn, rc: rcn}), 'numpy')
fE = sp.lambdify((a_, b_, ad_, bd_, p_), E.subs({K: Kn, rc: rcn}), 'numpy')
print('psi_dot =', sp.simplify(solv[P1]), flush=True)

# state: y = [ln a, ln b, Ha = a'/a, Hb = b'/b, psi] ; chi constraint Ha + 2 Hb = -K sin psi kept as a diagnostic
def rhs(t, y):
    la, lb, Ha, Hb, p = y
    A_, B_ = np.exp(la), np.exp(lb)
    adv, bdv = Ha * A_, Hb * B_
    return [Ha, Hb, fA(A_, B_, adv, bdv, p) / A_ - Ha**2, fB(A_, B_, adv, bdv, p) / B_ - Hb**2, fP(A_, B_, adv, bdv, p)]

def kretsch(y):
    la, lb, Ha, Hb, p = y
    A_, B_ = np.exp(la), np.exp(lb)
    add = fA(A_, B_, Ha * A_, Hb * B_, p) / A_; bdd = fB(A_, B_, Ha * A_, Hb * B_, p) / B_
    return 4 * add**2 + 8 * bdd**2 + 8 * (Ha * Hb)**2 + 4 * ((1 + (Hb * B_)**2) / B_**2)**2

def run(Msun, frac=0.75, Hcap=1e4):
    rs = 2.95325 * Msun
    r0 = frac * rs
    a0 = np.sqrt(rs / r0 - 1); Ha0 = rs / (2 * r0**2 * a0); Hb0 = -a0 / r0
    chi0 = -(Ha0 + 2 * Hb0)
    s0 = chi0 / Kn
    if abs(s0) > 1: return {'error': 'start |s|>1'}
    p0 = np.arcsin(s0)
    y0 = [np.log(a0), np.log(r0), Ha0, Hb0, p0]
    # re-impose chi constraint exactly via Ha
    ev = lambda t, y: abs(y[2]) + abs(y[3]) - Hcap * Kn
    ev.terminal = True
    TGR = quad(lambda rr: 1 / np.sqrt(rs / rr - 1), 0, r0)[0]
    sol = solve_ivp(rhs, [0, 5 * TGR + 100 * ell], y0, method='DOP853', rtol=1e-11, atol=1e-13, events=ev)
    Y = sol.y; Ts = sol.t
    bv = np.exp(Y[1]); av = np.exp(Y[0])
    Kr = np.array([kretsch(Y[:, i]) for i in range(len(Ts))])
    Ev = np.array([fE(av[i], bv[i], Y[2, i] * av[i], Y[3, i] * bv[i], Y[4, i]) for i in range(len(Ts))])
    chi_c = -(Y[2] + 2 * Y[3]) - Kn * np.sin(Y[4])
    sgn_b = np.sign(Y[3]); turns_b = np.where(np.diff(sgn_b) != 0)[0]
    i_on = np.argmax(np.abs(np.sin(Y[4])) > 0.999)
    sel = bv < 10 * bv[-1]
    # normalise E by the size of the individual GR terms a b^2 / b^2 = a
    Escale = np.abs(av) * (1 + (Y[3] * bv)**2 + np.abs(Y[2] * Y[3]) * bv**2)
    # GR horizon->r0 proper time
    T_h_to_r0 = quad(lambda rr: 1 / np.sqrt(rs / rr - 1), r0, rs)[0]
    return {
        'M_sun': Msun, 'start_r_over_rs': frac, 's_start': s0, 'status': int(sol.status), 'n_steps': len(Ts),
        'b_end_km': float(bv[-1]), 'b_min_km': float(bv.min()), 'b_turning_points': len(turns_b),
        'Kretschmann_end_km-4': float(Kr[-1]), 'Kretschmann_end_x_ell4': float(Kr[-1] * ell**4),
        'Kretschmann_slope_dlnK_dlnb_last_decade': float(np.polyfit(np.log(bv[sel]), np.log(Kr[sel]), 1)[0]),
        'b*Hb_end': float(bv[-1] * Y[3, -1]), 'a_slope_dlna_dlnb_last_decade': float(np.polyfit(Y[1][sel], Y[0][sel], 1)[0]),
        'psi_windings': float(abs(Y[4, -1] - Y[4, 0]) / (2 * np.pi)),
        'b_at_first_|s|=1_km': float(bv[i_on]), 'b_on_over_(ell^2 rs)^(1/3)': float(bv[i_on] / (ell**2 * rs)**(1 / 3)),
        'max_|chi constraint|/K': float(np.max(np.abs(chi_c)) / Kn),
        'max_|E|/scale': float(np.max(np.abs(Ev) / Escale)), 'E_start': float(Ev[0]),
        'tau_horizon_to_end_s': float((Ts[-1] + T_h_to_r0) / 299792.458),
        'tau_GR_horizon_to_sing_s': float((TGR + T_h_to_r0) / 299792.458),
    }

out = {'psi_dot_symbolic': str(sp.simplify(solv[P1]))[:400], 'runs': []}
for M in [2.0, 10.0, 1e6]:
    r = run(M); print(json.dumps(r), flush=True); out['runs'].append(r)
r = run(10.0, frac=0.9); print(json.dumps(r), flush=True); out['runs'].append(r)
r = run(10.0, Hcap=1e5); print(json.dumps(r), flush=True); out['runs'].append(r)
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
