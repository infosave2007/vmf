"""Verifier, M5/M6:
 (a) FLRW (k arbitrary, lapse N(t) kept): vector equation and the tt metric equation of the two-vector action,
     metric equation obtained by direct variation of the covariant density (same machinery as v1).
 (b) Flat space in null coordinates: A = F(u) du, B = G(u) du (null, divergence-free). Are the vector equations
     satisfied for arbitrary F, G?  What is the metric-equation residual (source for the metric)?
 (c) generic first-order statement behind M2: profile a = (r - r f - q(v)/2)/(2 r^2) solves the vector equation
     on ANY metric -f(v,r) dv^2 + 2 dv dr + r^2 dOmega^2, for an arbitrary function q(v)."""
import sys, time, json
import sympy as sp
from vcore import Geo, GeoLin, euler_lagrange_linear

t0 = time.time()
eps = sp.Symbol('epsilon')
ell, kap = sp.symbols('ell kappa', positive=True)
res = {}


def variation(g0, g0i, sq0, x, vectors, comps):
    """returns dict comp -> dict part -> E^{mu nu} (variation of sqrt(-g)*part w.r.t. g_{mu nu}, divided by sqrt(-g))"""
    phi = sp.Function('varphi')(*x)
    out = {}
    for (m, n) in comps:
        h = sp.zeros(4, 4); h[m, n] = phi; h[n, m] = phi
        G = GeoLin(g0, g0i, h, x, eps)
        parts = {'R': G.R}
        for name, W in vectors.items():
            parts[name] = G.LW(W)
        o = {}
        for key, Lag in parts.items():
            L1 = sp.diff(sp.expand(sq0 * G.sq_rel * Lag), eps).subs(eps, 0)
            el = euler_lagrange_linear(sp.expand(L1), phi, x)
            o[key] = sp.simplify(el / sq0 / (1 if m == n else 2))
        out[(m, n)] = o
    return out


# ---------------- (a) FLRW
t, r, th, ph, k = sp.symbols('t r theta phi k')
x = [t, r, th, ph]
a = sp.Function('a')(t); N = sp.Function('N')(t)
A0 = sp.Function('A0')(t); B0 = sp.Function('B0')(t)
g0 = sp.diag(-N**2, a**2 / (1 - k * r**2), a**2 * r**2, a**2 * r**2 * sp.sin(th)**2)
g0i = sp.diag(-1 / N**2, (1 - k * r**2) / a**2, 1 / (a**2 * r**2), 1 / (a**2 * r**2 * sp.sin(th)**2))
sq0 = N * a**3 * r**2 * sp.sin(th) / sp.sqrt(1 - k * r**2)
geo = Geo(g0, x, simp=sp.simplify)
H = sp.Symbol('H')
toH = lambda e: sp.factor(sp.simplify(e.subs(sp.Derivative(a, t), H * a * N).subs(N, 1).doit().subs(sp.Derivative(a, t), H * a)))
vA = [sp.simplify(e) for e in geo.vec_eq([A0, 0, 0, 0])]
# set N = 1 after computing
vA_N1 = [sp.factor(sp.simplify(e.subs(N, 1).doit().subs(sp.Derivative(a, t), H * a))) for e in vA]
res['flrw_vector_eq_A_components_N=1'] = [str(e) for e in vA_N1]
print('FLRW vector eq (N=1):', vA_N1, round(time.time() - t0, 1)); sys.stdout.flush()
E = variation(g0, g0i, sq0, x, {'LA': [A0, 0, 0, 0], 'LB': [B0, 0, 0, 0]}, [(0, 0), (1, 1)])
out = {}
for comp, d in E.items():
    for key, val in d.items():
        e = val.subs(N, 1).doit()
        e = e.subs(sp.Derivative(a, (t, 2)), (sp.Symbol('Hdot') + H**2) * a).subs(sp.Derivative(a, t), H * a)
        out['E^%d%d_%s' % (comp[0], comp[1], key)] = str(sp.factor(sp.simplify(e)))
res['flrw_metric_eq_parts_N=1'] = out
print(json.dumps(out, indent=1), round(time.time() - t0, 1)); sys.stdout.flush()

# ---------------- (b) flat space, null plane waves
u, v, y, z = sp.symbols('u v y z')
xn = [u, v, y, z]
gflat = sp.Matrix([[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
F = sp.Function('F')(u); Gf = sp.Function('G')(u)
geo = Geo(gflat, xn)
res['flat_planewave_vec_eq_A=F(u)du'] = [str(sp.simplify(e)) for e in geo.vec_eq([F, 0, 0, 0])]
res['flat_planewave_norm_div'] = [str(geo.sq([F, 0, 0, 0])), str(sp.simplify(geo.div([F, 0, 0, 0])))]
comps = [(m, n) for m in range(4) for n in range(m, 4)]
E = variation(gflat, gflat.inv(), sp.Integer(1), xn, {'LA': [F, 0, 0, 0]}, comps)
res['flat_planewave_metric_source_calT^{mu nu}[F(u)du]'] = {str(c): str(sp.simplify(d['LA'])) for c, d in E.items()}
print('plane wave:', res['flat_planewave_vec_eq_A=F(u)du'], res['flat_planewave_metric_source_calT^{mu nu}[F(u)du]'], round(time.time() - t0, 1))
# a more general flat-space test: transverse dependence A = F(u,y,z) du (still null; div = 0)
F3 = sp.Function('F')(u, y, z)
res['flat_vec_eq_A=F(u,y,z)du'] = [str(sp.simplify(e)) for e in geo.vec_eq([F3, 0, 0, 0])]
E3 = variation(gflat, gflat.inv(), sp.Integer(1), xn, {'LA': [F3, 0, 0, 0]}, comps)
res['flat_metric_source_calT^{mu nu}[F(u,y,z)du]'] = {str(c): str(sp.simplify(d['LA'])) for c, d in E3.items()}
print('F(u,y,z):', res['flat_vec_eq_A=F(u,y,z)du'], res['flat_metric_source_calT^{mu nu}[F(u,y,z)du]'], round(time.time() - t0, 1))

# ---------------- (c) vector profile on a generic EF metric
vv, rr = sp.symbols('v r')
f = sp.Function('f')(vv, rr); q = sp.Function('q')(vv)
gEF = sp.Matrix([[-f, 1, 0, 0], [1, 0, 0, 0], [0, 0, rr**2, 0], [0, 0, 0, rr**2 * sp.sin(th)**2]])
geo = Geo(gEF, [vv, rr, th, ph], simp=lambda e: sp.cancel(sp.together(e)))
prof = (rr - rr * f - q / 2) / (2 * rr**2)
res['vector_eq_on_generic_f(v,r)_with_profile_q(v)'] = [str(sp.simplify(e)) for e in geo.vec_eq([prof, 0, 0, 0])]
c = sp.Function('c')(vv, rr)
gen = [sp.factor(sp.simplify(e)) for e in geo.vec_eq([c, 0, 0, 0])]
res['vector_eq_on_generic_f(v,r)_generic_a(v,r)dv'] = [str(e) for e in gen]
print('generic profile:', res['vector_eq_on_generic_f(v,r)_with_profile_q(v)'])
print('generic a(v,r) dv:', gen)
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v3_flrw_and_planewave_results.json', 'w'), indent=1)
