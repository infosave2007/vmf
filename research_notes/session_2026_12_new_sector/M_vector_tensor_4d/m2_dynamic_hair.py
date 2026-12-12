"""M2/M7: is the hair conserved in time?  Own derivation of the time-dependent spherically symmetric equations:
reduced action with all fields functions of (v, r):
ds^2 = -F dv^2 + 2 K dv dr + P dr^2 + S^2 dOmega^2,  A = av dv + ar dr,  B = bv dv + br dr.
Substitute a Vaidya-like configuration built from the static solution with M -> M(v), q_a -> q_a(v), q_b -> q_b(v)."""
import json, time, sys, pickle
import sympy as sp
from sympy.calculus.euler import euler_equations
from m_core import Geo

t0 = time.time()
v, r, mu, ph = sp.symbols('v r mu phi')
ell = sp.Symbol('ell', positive=True)
names = ['F', 'K', 'P', 'S', 'av', 'ar', 'bv', 'br']
F, K, P, S, av, ar, bv, br = fields = [sp.Function(n)(v, r) for n in names]
g = sp.Matrix([[-F, K, 0, 0], [K, P, 0, 0], [0, 0, S**2 / (1 - mu**2), 0], [0, 0, 0, S**2 * (1 - mu**2)]])
simp = lambda e: sp.cancel(sp.together(e))
geo = Geo([v, r, mu, ph], g, simp=simp)
sqrtg = sp.sqrt(F * P + K**2) * S**2
Lag = sqrtg * (geo.R + ell**2 * (simp(geo.LW([av, ar, 0, 0])) - simp(geo.LW([bv, br, 0, 0]))))
print('lagrangian built', round(time.time() - t0, 1)); sys.stdout.flush()
eqs = euler_equations(Lag, fields, [v, r])
E = {n: (e.lhs - e.rhs) for n, e in zip(names, eqs)}
print('EL built', round(time.time() - t0, 1)); sys.stdout.flush()
with open('m2_dynamic_EL.pkl', 'wb') as fh:
    pickle.dump({'E': E, 'Lag': Lag}, fh)

Mf = sp.Function('M')(v); qa = sp.Function('q_a')(v); qb = sp.Function('q_b')(v)


def run(fexpr, aexpr, bexpr, label, res):
    sub = {F: fexpr, K: sp.Integer(1), P: sp.Integer(0), S: r, av: aexpr, ar: sp.Integer(0), bv: bexpr, br: sp.Integer(0)}
    o = {}
    for n, e in E.items():
        val = sp.factor(sp.simplify(e.subs(sub).doit()))
        o[n] = str(val)
    res[label] = o
    print(label, json.dumps(o, indent=1), round(time.time() - t0, 1)); sys.stdout.flush()


res = {}
# static sanity in (v, r) chart
M0, q0a, q0b = sp.symbols('M q_a q_b')
f9s = 1 - (8 * M0 * r**3 + ell**2 * (q0a**2 - q0b**2)) / (4 * r * (r**3 + (q0a - q0b) * ell**2))
run(f9s, (r - r * f9s - q0a / 2) / (2 * r**2), (r - r * f9s - q0b / 2) / (2 * r**2), 'static_general_eq9_in_v_r_chart', res)
# (a) regular family with M(v), q_a(v), q_b = -q_a(v)
f11 = 1 - 2 * Mf * r**2 / (r**3 + 2 * qa * ell**2)
run(f11, (r - r * f11 - qa / 2) / (2 * r**2), (r - r * f11 + qa / 2) / (2 * r**2), 'vaidya_regular_M(v)_qa(v)', res)
# (b) general family with M(v), q_a(v), q_b(v)
f9 = 1 - (8 * Mf * r**3 + ell**2 * (qa**2 - qb**2)) / (4 * r * (r**3 + (qa - qb) * ell**2))
run(f9, (r - r * f9 - qa / 2) / (2 * r**2), (r - r * f9 - qb / 2) / (2 * r**2), 'vaidya_general_M(v)_qa(v)_qb(v)', res)
res['note'] = ('Ingoing null dust minimally coupled to the metric sources only the P (g_rr) equation, with an r-independent right-hand side '
               '(T_vv = L(v)/(4 pi r^2)). All other residuals must vanish for a solution.')
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('m2_dynamic_hair_results.json', 'w'), indent=1)
