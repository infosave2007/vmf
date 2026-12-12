"""Verifier, extra checks:
 (i)   FLRW with k != 0: the vector branch gives Friedmann eq. as a function of psi = H^2 + k/a^2 only.
 (ii)  mass term in the ingoing ansatz A = c(v,r) dv: exact integral of the vector equation.
 (iii) leading divergence at r -> 0 of the individual vector contributions to the metric equations on Hayward.
 (iv)  static (t,r) gauge: d/dr of the first integral Q is a combination of vector equations only.
 (v)   tensor modes on flat FLRW: coefficients of gamma_tt and gamma_zz in the linearised xy equation."""
import sys, time, json, pickle
import sympy as sp
from vcore import Geo, GeoLin, euler_lagrange_linear

t0 = time.time()
res = {}
ell, kap = sp.symbols('ell kappa', positive=True)

# (i)
H, s, A0, a = sp.symbols('H s A0 a')
k = -s**2 * a**2                       # k/a^2 = -s^2
vec = A0 * ((A0 + H)**2 * a**2 + k)    # from v3: E^t ~ A0 [ (A0+H)^2 a^2 + k ]
roots = sp.solve(sp.expand(vec / a**2), A0)
res['flrw_k_vector_roots'] = [str(r) for r in roots]
fried_A = lambda A: A**2 * (3 * A**2 + 8 * A * H + 6 * H**2 + 2 * k / a**2)
psi = H**2 + k / a**2
res['flrw_k_vector_term_on_branch_A0=-H+s_minus_psi^2'] = str(sp.expand(fried_A(-H + s) - psi**2))
res['flrw_k_vector_term_on_branch_A0=-H-s_minus_psi^2'] = str(sp.expand(fried_A(-H - s) - psi**2))
print('(i)', res); sys.stdout.flush()

# (ii)
v, r, th, ph = sp.symbols('v r theta phi')
x = [v, r, th, ph]
f = sp.Function('f')(v, r); c = sp.Function('c')(v, r); q = sp.Function('q')(v)
gEF = sp.Matrix([[-f, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]])
geo = Geo(gEF, x, simp=lambda e: sp.cancel(sp.together(e)))
Nn, m = sp.symbols('N_A m_A', positive=True)
# Lagrangian  ell^2 L[A] - N m^2 A^2/2  ->  8 ell^2 E^mu - N m^2 A^mu = 0
E = geo.vec_eq([c, 0, 0, 0]); Wu = geo.up([c, 0, 0, 0])
eqm = [sp.simplify(8 * ell**2 * E[i] - Nn * m**2 * Wu[i]) for i in range(4)]
cm = (r - r * f - q / 2) / (2 * r**2) + Nn * m**2 * r / (48 * ell**2)
res['massive_vec_eq_generic'] = [str(sp.factor(e)) for e in eqm]
res['massive_vec_eq_with_c=(r-rf-q/2)/(2r^2)+N m^2 r/(48 ell^2)'] = [str(sp.simplify(e.subs(c, cm).doit())) for e in eqm]
res['massive_vec_eq_with_massless_profile'] = [str(sp.factor(sp.simplify(e.subs(c, (r - r * f - q / 2) / (2 * r**2)).doit()))) for e in eqm]
print('(ii)', res['massive_vec_eq_with_c=(r-rf-q/2)/(2r^2)+N m^2 r/(48 ell^2)'], res['massive_vec_eq_with_massless_profile']); sys.stdout.flush()

# (iii)
Ev = pickle.load(open('v1_E_metric.pkl', 'rb'))
fF = sp.Function('f')(v, r); aF = sp.Function('a')(v, r); a1F = sp.Function('a1')(v, r)
M = sp.Symbol('M', positive=True)
fH = 1 - 2 * M * r**2 / (r**3 + 2 * M * ell**2)
aH = (r - r * fH - M / 2) / (2 * r**2)
tvr = sp.simplify(Ev[(0, 1)]['LA'].subs({fF: fH, aF: aH, a1F: 0}).doit())
res['calT^{vr}[A]_on_Hayward'] = str(sp.factor(tvr))
res['calT^{vr}[A]_leading_at_r->0'] = str(sp.limit(tvr * r**6, r, 0)) + ' / r^6'
res['a_leading_at_r->0'] = str(sp.limit(aH * r**2, r, 0)) + ' / r^2'
print('(iii)', res['calT^{vr}[A]_leading_at_r->0'], res['a_leading_at_r->0']); sys.stdout.flush()

# (iv)
t = sp.Symbol('t')
N = sp.Function('N')(r); ff = sp.Function('f')(r); w0 = sp.Function('w0')(r); w1 = sp.Function('w1')(r)
g = sp.diag(-N**2 * ff, 1 / ff, r**2, r**2 * sp.sin(th)**2)
geo = Geo(g, [t, r, th, ph], simp=lambda e: sp.cancel(sp.together(e)))
Ev4 = [sp.together(e) for e in geo.vec_eq([w0, w1, 0, 0])]
Q = r * (1 - (1 + r * w1)**2 * ff + r**2 * w0**2 / (ff * N**2))
dQ = sp.diff(Q, r)
al, be = sp.symbols('alpha beta')
# match coefficients of w0' and w1' (N'', f'' must cancel by themselves)
expr = sp.expand(sp.together(dQ - al * Ev4[0] - be * Ev4[1]))
num = sp.numer(sp.together(expr))
c0 = sp.Poly(num, sp.Derivative(w0, r), sp.Derivative(w1, r))
sol = sp.solve([c0.coeff_monomial(sp.Derivative(w0, r)), c0.coeff_monomial(sp.Derivative(w1, r))], [al, be], dict=True)
rem = [sp.simplify(expr.subs(sl)) for sl in sol]
res['first_integral_dQ/dr = alpha E^t + beta E^r'] = {'solutions': [str({k_: sp.factor(v_) for k_, v_ in sl.items()}) for sl in sol],
                                                      'remainder': [str(e) for e in rem]}
print('(iv)', res['first_integral_dQ/dr = alpha E^t + beta E^r']); sys.stdout.flush()
json.dump(res, open('v6_extra_checks_results.json', 'w'), indent=1)

# (v) tensor mode on flat FLRW, N = 1
eps, dl = sp.symbols('epsilon delta')
tt, xx, yy, zz = sp.symbols('t x y z'); X = [tt, xx, yy, zz]
aa = sp.Function('a')(tt); gam = sp.Function('gamma')(tt, zz)
Aa = sp.Function('A0')(tt); Bb = sp.Function('B0')(tt)
g0 = sp.Matrix([[-1, 0, 0, 0], [0, aa**2, dl * aa**2 * gam, 0], [0, dl * aa**2 * gam, aa**2, 0], [0, 0, 0, aa**2]])
g0i = sp.Matrix([[-1, 0, 0, 0], [0, 1 / aa**2, -dl * gam / aa**2, 0], [0, -dl * gam / aa**2, 1 / aa**2, 0], [0, 0, 0, 1 / aa**2]])
phi = sp.Function('varphi')(*X)
h = sp.zeros(4, 4); h[1, 2] = phi; h[2, 1] = phi
GL = GeoLin(g0, g0i, h, X, eps)
parts = {'R': GL.R, 'LA': GL.LW([Aa, 0, 0, 0]), 'LB': GL.LW([Bb, 0, 0, 0])}
out = {}
for key, Lag in parts.items():
    L1 = sp.diff(sp.expand(aa**3 * GL.sq_rel * Lag), eps).subs(eps, 0)
    L1 = sp.expand(L1)
    L1 = sum(L1.coeff(dl, j) * dl**j for j in (0, 1, 2))     # the inverse metric is exact to O(delta) only; keep low orders
    el = euler_lagrange_linear(L1, phi, X) / aa**3 / 2
    lin = sp.expand(sp.diff(el, dl).subs(dl, 0))
    zero = sp.simplify(el.subs(dl, 0))
    out[key] = {'order0': str(zero),
                'coeff_gamma_tt': str(sp.factor(lin.coeff(sp.Derivative(gam, (tt, 2))))),
                'coeff_gamma_zz': str(sp.factor(lin.coeff(sp.Derivative(gam, (zz, 2))))),
                'coeff_gamma_t': str(sp.factor(lin.coeff(sp.Derivative(gam, tt))))}
res['tensor_mode_xy_equation_parts'] = out
print('(v)', json.dumps(out, indent=1))
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v6_extra_checks_results.json', 'w'), indent=1)
