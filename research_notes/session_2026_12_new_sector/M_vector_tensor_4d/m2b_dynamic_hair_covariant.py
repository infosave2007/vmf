"""Independent check of m2_dynamic_hair.py with the covariant equations (paper's calT_{mu nu} typed from TeX, and the
covariant vector equation), in the (v, r) chart, for M(v), q_a(v), q_b(v) arbitrary functions of advanced time."""
import json, sys, time
import sympy as sp
from m_core import Geo
t0 = time.time()
v, r, mu, ph = sp.symbols('v r mu phi')
ell = sp.Symbol('ell', positive=True)
Mf = sp.Function('M')(v); qa = sp.Function('q_a')(v); qb = sp.Function('q_b')(v)
f = 1 - (8 * Mf * r**3 + ell**2 * (qa**2 - qb**2)) / (4 * r * (r**3 + (qa - qb) * ell**2))
a = (r - r * f - qa / 2) / (2 * r**2); b = (r - r * f - qb / 2) / (2 * r**2)
g = sp.Matrix([[-f, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2 / (1 - mu**2), 0], [0, 0, 0, r**2 * (1 - mu**2)]])
simp = lambda e: sp.cancel(sp.together(e))
geo = Geo([v, r, mu, ph], g, simp=simp)
A = [a, 0, 0, 0]; B = [b, 0, 0, 0]
out = {}
VA = [sp.simplify(x) for x in geo.vec_eq(A)]; VB = [sp.simplify(x) for x in geo.vec_eq(B)]
out['vector_eq_A'] = [str(x) for x in VA]; out['vector_eq_B'] = [str(x) for x in VB]
print('vector eqs', VA, VB, round(time.time() - t0, 1)); sys.stdout.flush()
TA = geo.Tcal(A); TB = geo.Tcal(B)
Ed = (geo.Gdn - ell**2 * (TA - TB)).applyfunc(lambda e: sp.factor(sp.simplify(e)))
out['metric_eq_G_minus_ell2(TA-TB)_lower'] = {('%d%d' % (i, j)): str(Ed[i, j]) for i in range(4) for j in range(i, 4)}
print('metric eqs', out['metric_eq_G_minus_ell2(TA-TB)_lower'], round(time.time() - t0, 1)); sys.stdout.flush()
out['A_norm'] = str(sp.simplify(geo.sq(A)))
# curvature invariant depends on v through the hair: Ricci scalar
out['ricci_scalar_regular_family_depends_on_qa(v)'] = str(sp.factor(sp.simplify(geo.R.subs(qb, -qa))))
# Kodama / Misner-Sharp mass m(v,r) = r (1 - f)/2
out['misner_sharp_mass'] = str(sp.factor(sp.simplify(r * (1 - f) / 2)))
out['note'] = 'G_vv - ... = 2 M\'(v)/r^2 is the Vaidya null-dust term 8 pi T_vv with T_vv = M\'/(4 pi r^2); nothing constrains q_a\'(v), q_b\'(v).'
json.dump(out, open('m2b_dynamic_hair_covariant_results.json', 'w'), indent=1)
