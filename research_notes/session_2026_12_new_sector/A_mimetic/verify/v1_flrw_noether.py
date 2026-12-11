"""Verifier, C1: FLRW bounce law via the Noether energy of the N=1 minisuperspace Lagrangian (different method
from builder's full (N,a,phi,lam) Euler-Lagrange + fluid identification).

L(a, a') = -3 M^2 a a'^2 + a^3 F(chi) - a^3 rho(a),  chi = box phi = -3 a'/a  (phi = t, N = 1 forced by mimetic constraint)
Energy E = a' dL/da' - L is conserved (no explicit t) -> E = a^3 [rho + chi F' - F - 3 M^2 H^2] = -C (mimetic dust).
Then numerically integrate the a Euler-Lagrange equation (second order) in variables (ln a, psi) with Radau, M = 1.
"""
import json, numpy as np, sympy as sp
from scipy.integrate import solve_ivp

t = sp.symbols('t')
a = sp.Function('a')(t)
Fs = sp.Function('F'); rho = sp.Function('rho')
chi = -3 * sp.diff(a, t) / a
L = -3 * a * sp.diff(a, t)**2 + a**3 * Fs(chi) - a**3 * rho(a)
ad = sp.diff(a, t)
E = sp.simplify(ad * sp.diff(L, ad) - L)
out = {'Noether_energy': str(E)}

# explicit F and the law, using s (first sheet) and then generic sheet via c = cos psi with sign
s, Kc = sp.symbols('s K', positive=True)
rc = sp.Rational(4, 3) * Kc**2            # rho_c/M^2 = (4/3) K^2
F = rc / 2 * (1 + s**2 / 2 - sp.sqrt(1 - s**2) - s * sp.asin(s))
chiv = Kc * s
Fp = sp.simplify(sp.diff(F, s) / Kc)
rho_f = sp.simplify(chiv * Fp - F)
H2 = chiv**2 / 9
rho_m = sp.simplify(3 * H2 - rho_f)       # C = 0
x = sp.simplify(rho_m / rc)
out['rho_f'] = str(rho_f); out['x(s)'] = str(x)
out['law_residual_sheet1'] = str(sp.simplify(H2 - rc * x * (1 - x) / 3))
# second sheet: sqrt(1-s^2) -> -sqrt(1-s^2), arcsin s -> pi - arcsin s
F2 = rc / 2 * (1 + s**2 / 2 + sp.sqrt(1 - s**2) - s * (sp.pi - sp.asin(s)))
Fp2 = sp.simplify(sp.diff(F2, s) / Kc)
rho_f2 = sp.simplify(chiv * Fp2 - F2)
x2 = sp.simplify((3 * H2 - rho_f2) / rc)
out['x2(s)'] = str(x2)
out['law_residual_sheet2'] = str(sp.simplify(H2 - rc * x2 * (1 - x2) / 3))
# small-s expansion of F
out['F_series'] = str(sp.series(F, s, 0, 8))
# F'' sign
Fpp = sp.simplify(sp.diff(Fp, s) / Kc)
out['F_pp'] = str(Fpp)

# numeric: a-EL equation. dL/da' = -6 a a' - 3 a^2 F'(chi); d/dt -> uses F''(chi) chi'. Work in psi with chi = K sin psi.
Kn = 1.0; rcn = 4 / 3
def Fpsi(p): return rcn / 2 * (1 + np.sin(p)**2 / 2 - np.cos(p) - p * np.sin(p))
def Fp_psi(p): return rcn / (2 * Kn) * (np.sin(p) - p)          # F'(chi) on Riemann surface
def dFp_dpsi(p): return rcn / (2 * Kn) * (np.cos(p) - 1)
# EL: d/dt(-6 a a' - 3 a^2 F') - [ -3 a'^2 + 3 a^2 F + a^3 F' (3 a'/a^2) - 3 a^2 rho - a^3 rho_a ] = 0
# with a' = a H, H = -chi/3 = -K sin psi /3; a'' = a (H' + H^2), H' = -K cos psi psi'/3
def rhs(tt, y, rr):
    lna, p = y
    A = np.exp(lna); Hh = -Kn * np.sin(p) / 3
    rho_ = rr / A**4; rho_a = -4 * rr / A**5
    ad_ = A * Hh
    # d/dt(-6 a a') = -6 a'^2 - 6 a a'' = -6 a'^2 - 6 a^2 (H' + H^2)
    # d/dt(-3 a^2 F') = -6 a a' F' - 3 a^2 dFp_dpsi psi'
    # H' = -K cos p psi'/3
    rest = (-6 * ad_**2 - 6 * A**2 * Hh**2 - 6 * A * ad_ * Fp_psi(p)
            - (-3 * ad_**2 + 3 * A**2 * Fpsi(p) + A**3 * Fp_psi(p) * 3 * ad_ / A**2 - 3 * A**2 * rho_ - A**3 * rho_a))
    coef = -6 * A**2 * (-Kn * np.cos(p) / 3) - 3 * A**2 * dFp_dpsi(p)
    return [Hh, -rest / coef]

rr = 1.0; x0 = 1e-4
a0 = (rr / (rcn * x0))**0.25
p0 = np.arccos(1 - 2 * x0)          # sin>0 -> H<0 contracting
sol = solve_ivp(rhs, [0, 300], [np.log(a0), p0], args=(rr,), method='Radau', rtol=1e-11, atol=1e-13, max_step=0.05)
A = np.exp(sol.y[0]); p = sol.y[1]
rho_ = rr / A**4; xx = rho_ / rcn; Hh = -Kn * np.sin(p) / 3
res = Hh**2 - rho_ * (1 - xx) / 3
Ener = A**3 * (rho_ + Kn * np.sin(p) * Fp_psi(p) - Fpsi(p) - 3 * Hh**2)
out['numeric'] = {'x_max': float(xx.max()), 'max_abs_resid_over_Hmax2': float(np.max(np.abs(res)) / (rcn / 12)),
                  'energy_drift': float(np.max(np.abs(Ener - Ener[0]))), 'H_start': float(Hh[0]), 'H_end': float(Hh[-1]),
                  'psi_end_over_pi': float(p[-1] / np.pi), 'x_end': float(xx[-1]),
                  'coef_min_over_a2': float(np.min(np.abs(-6 * (-Kn * np.cos(p) / 3) - 3 * (rcn / (2 * Kn)) * (np.cos(p) - 1))))}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
