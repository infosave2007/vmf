"""M1: own derivation of the static spherically symmetric field equations from the covariant action
by varying the reduced action with independent g_tt, g_tr, g_rr, areal radius and both components of each vector.
ds^2 = -h dt^2 + 2 k dt dr + p dr^2 + S^2 dOmega^2,  A = a0 dt + a1 dr,  B = b0 dt + b1 dr  (all functions of r).
Then substitute the solutions of arXiv 2508.00686.  No fitting, no numbers."""
import json, time, sys
import sympy as sp
from sympy.calculus.euler import euler_equations
from m_core import Geo

t0 = time.time()
r, mu, ph, tt = sp.symbols('r mu phi t')
ell, kap = sp.symbols('ell kappa', positive=True)
M, qa, qb = sp.symbols('M q_a q_b', real=True)
h, k, p, S, a0, a1, b0, b1 = [sp.Function(n)(r) for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']]
fields = [h, k, p, S, a0, a1, b0, b1]

g = sp.Matrix([[-h, k, 0, 0], [k, p, 0, 0], [0, 0, S**2 / (1 - mu**2), 0], [0, 0, 0, S**2 * (1 - mu**2)]])
simp = lambda e: sp.cancel(sp.together(e))
geo = Geo([tt, r, mu, ph], g, simp=simp)
A = [a0, a1, 0, 0]
B = [b0, b1, 0, 0]
sqrtg = sp.sqrt(h * p + k**2) * S**2          # sqrt(-det g) for the (t,r,mu,phi) chart
LA = simp(geo.LW(A)); LB = simp(geo.LW(B))
Lag = sqrtg * (geo.R + ell**2 * (LA - kap * LB))
print('lagrangian built', round(time.time() - t0, 1), 's; depends on mu:', Lag.has(mu)); sys.stdout.flush()

eqs = euler_equations(Lag, fields, r)
E = {str(f.func): (e.lhs - e.rhs) for f, e in zip(fields, eqs)}
print('EL equations built', round(time.time() - t0, 1), 's'); sys.stdout.flush()

f = sp.Function('f')(r)


def substitute(fexpr, aexpr, bexpr, extra=None):
    sub = {h: fexpr, k: sp.Integer(0), p: 1 / fexpr, S: r, a0: aexpr, a1: aexpr / fexpr, b0: bexpr, b1: bexpr / fexpr}
    out = {}
    for name, e in E.items():
        v = e.subs(sub).doit()
        if extra:
            v = v.subs(extra)
        v = sp.simplify(v)
        out[name] = v
    return out


res = {}
# (i) general two-hair solution, eq. (8)-(9), kappa = 1
f9 = 1 - (8 * M * r**3 + ell**2 * (qa**2 - qb**2)) / (4 * r * (r**3 + (qa - qb) * ell**2))
a9 = (r - r * f9 - qa / 2) / (2 * r**2)
b9 = (r - r * f9 - qb / 2) / (2 * r**2)
o = substitute(f9, a9, b9, {kap: 1})
res['general_eq9_kappa1'] = {n: str(v) for n, v in o.items()}
print('general (9):', res['general_eq9_kappa1'], round(time.time() - t0, 1)); sys.stdout.flush()

# (ii) regular family q_b = -q_a, eq. (11)
f11 = 1 - 2 * M * r**2 / (r**3 + 2 * qa * ell**2)
o = substitute(f11, (r - r * f11 - qa / 2) / (2 * r**2), (r - r * f11 + qa / 2) / (2 * r**2), {kap: 1})
res['regular_eq11'] = {n: str(v) for n, v in o.items()}
print('regular (11):', res['regular_eq11']); sys.stdout.flush()

# (iii) Hayward: q_a = M, q_b = -M
fH = 1 - 2 * M * r**2 / (r**3 + 2 * M * ell**2)
o = substitute(fH, (r - r * fH - M / 2) / (2 * r**2), (r - r * fH + M / 2) / (2 * r**2), {kap: 1})
res['hayward_qa_eq_M'] = {n: str(v) for n, v in o.items()}
print('Hayward:', res['hayward_qa_eq_M']); sys.stdout.flush()

# (iv) negative controls: Hayward metric with vectors switched off; Hayward with wrong hair sign for B
o = substitute(fH, sp.Integer(0), sp.Integer(0), {kap: 1})
res['control_hayward_no_vectors'] = {n: str(v) for n, v in o.items()}
print('control (no vectors):', res['control_hayward_no_vectors']); sys.stdout.flush()
o = substitute(fH, (r - r * fH - M / 2) / (2 * r**2), (r - r * fH - M / 2) / (2 * r**2), {kap: 1})
res['control_hayward_qb_eq_plus_M'] = {n: str(sp.factor(v)) for n, v in o.items()}
print('control (q_b=+M):', res['control_hayward_qb_eq_plus_M']); sys.stdout.flush()

# (v) Schwarzschild with A = B (stealth hair q_a = q_b = q)
q = sp.Symbol('q')
fS = 1 - 2 * M / r
o = substitute(fS, (r - r * fS - q / 2) / (2 * r**2), (r - r * fS - q / 2) / (2 * r**2), {kap: 1})
res['schwarzschild_qa_eq_qb'] = {n: str(v) for n, v in o.items()}
print('Schwarzschild q_a=q_b:', res['schwarzschild_qa_eq_qb']); sys.stdout.flush()

# (vi) Minkowski with hair q_b = -q_a (M = 0 in eq. 11)
o = substitute(sp.Integer(1), -q / (4 * r**2), q / (4 * r**2), {kap: 1})
res['minkowski_with_hair_M0'] = {n: str(v) for n, v in o.items()}
print('Minkowski with hair:', res['minkowski_with_hair_M0']); sys.stdout.flush()

# save the generic EL equations for later scripts
import pickle
with open('m1_static_EL.pkl', 'wb') as fh:
    pickle.dump({'E': E, 'Lag': Lag}, fh)

res['_meta'] = {'fields_varied': [str(x) for x in fields], 'all_zero_general': all(v == '0' for v in res['general_eq9_kappa1'].values()),
                'all_zero_hayward': all(v == '0' for v in res['hayward_qa_eq_M'].values()), 'seconds': round(time.time() - t0, 1)}
json.dump(res, open('m1_static_results.json', 'w'), indent=1)
print(res['_meta'])
