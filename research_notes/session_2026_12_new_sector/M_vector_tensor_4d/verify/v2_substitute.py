"""Verifier, M1/M2: substitute solutions of arXiv 2508.00686 into
 (i) the metric equations from v1 (direct variation, all 10 components),
 (ii) the vector equation (all 4 components for A and for B), computed covariantly with vcore.Geo.
Static and time-dependent (M(v), q_a(v), q_b(v)) cases, plus negative controls."""
import sys, time, pickle, json
import sympy as sp
from vcore import Geo

t0 = time.time()
v, r, th, ph = sp.symbols('v r theta phi')
ell, kap = sp.symbols('ell kappa', positive=True)
x = [v, r, th, ph]
fF = sp.Function('f')(v, r)
aF = sp.Function('a')(v, r); a1F = sp.Function('a1')(v, r)
bF = sp.Function('b')(v, r); b1F = sp.Function('b1')(v, r)
E = pickle.load(open('v1_E_metric.pkl', 'rb'))
simp = lambda e: sp.factor(sp.cancel(sp.together(e)))
res = {}

# ---- sanity 1: R-part of the variation equals -G^{mu nu} for generic f(v,r)
g0 = sp.Matrix([[-fF, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]])
geo0 = Geo(g0, x, simp=lambda e: sp.cancel(sp.together(e)))
ok = True
for (m, n), d in E.items():
    diff = sp.simplify(d['R'].doit() + geo0.Gup[m, n])
    ok = ok and (diff == 0)
res['sanity_R_variation_equals_minus_Einstein_generic_f'] = bool(ok)
print('sanity R-part = -G^{mu nu}:', ok, round(time.time() - t0, 1)); sys.stdout.flush()


def metric_res(fe, ae, a1e, be, b1e, kappa=1):
    sub = {fF: fe, aF: ae, a1F: a1e, bF: be, b1F: b1e}
    out = {}
    for (m, n), d in E.items():
        tot = d['R'] + ell**2 * (d['LA'] - kappa * d['LB'])
        val = simp(tot.subs(sub).doit())
        out['E^%s%s' % ('vrtp'[m], 'vrtp'[n])] = str(val)
    return out


def vector_res(fe, ae, a1e, be, b1e):
    g = sp.Matrix([[-fe, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]])
    geo = Geo(g, x, simp=lambda e: sp.cancel(sp.together(e)))
    out = {}
    for name, W in (('A', [ae, a1e, 0, 0]), ('B', [be, b1e, 0, 0])):
        out['vec_' + name] = [str(simp(e)) for e in geo.vec_eq(W)]
        out['norm_' + name] = str(simp(geo.sq(W)))
    return out


def run(label, fe, ae, be, a1e=0, b1e=0, kappa=1):
    o = metric_res(fe, ae, a1e, be, b1e, kappa)
    o.update(vector_res(fe, ae, a1e, be, b1e))
    nz = {k: val for k, val in o.items() if not k.startswith('norm') and val not in ('0', "['0', '0', '0', '0']")}
    res[label] = {'all': o, 'nonzero': nz}
    print(label, 'NONZERO:', json.dumps(nz, indent=1), round(time.time() - t0, 1)); sys.stdout.flush()


M, qa, qb = sp.symbols('M q_a q_b')
prof = lambda fe, q: (r - r * fe - q / 2) / (2 * r**2)
f9 = 1 - (8 * M * r**3 + ell**2 * (qa**2 - qb**2)) / (4 * r * (r**3 + (qa - qb) * ell**2))
f11 = 1 - 2 * M * r**2 / (r**3 + 2 * qa * ell**2)
fH = 1 - 2 * M * r**2 / (r**3 + 2 * M * ell**2)
run('static_general_eq9', f9, prof(f9, qa), prof(f9, qb))
run('static_regular_eq11', f11, prof(f11, qa), prof(f11, -qa))
run('static_Hayward_qa=M_qb=-M', fH, prof(fH, M), prof(fH, -M))
# controls
run('CONTROL_Hayward_no_vectors', fH, sp.Integer(0), sp.Integer(0))
run('CONTROL_Hayward_qb=+M', fH, prof(fH, M), prof(fH, M))
run('CONTROL_Hayward_profile_wrong_factor', fH, prof(fH, M) * 2, prof(fH, -M) * 2)
run('CONTROL_Hayward_A_only_B_zero', fH, prof(fH, M), sp.Integer(0))
run('CONTROL_Hayward_swap_A_B', fH, prof(fH, -M), prof(fH, M))
run('Schwarzschild_A=B_any_q (stealth)', 1 - 2 * M / r, (2 * M - qa / 2) / (2 * r**2), (2 * M - qa / 2) / (2 * r**2))
# time dependence
Mv = sp.Function('M')(v); qav = sp.Function('q_a')(v); qbv = sp.Function('q_b')(v)
f9v = 1 - (8 * Mv * r**3 + ell**2 * (qav**2 - qbv**2)) / (4 * r * (r**3 + (qav - qbv) * ell**2))
run('dynamic_general_M(v)_qa(v)_qb(v)', f9v, prof(f9v, qav), prof(f9v, qbv))
f11v = 1 - 2 * M * r**2 / (r**3 + 2 * qav * ell**2)
run('dynamic_regular_M_const_qa(v)_qb=-qa(v)', f11v, prof(f11v, qav), prof(f11v, -qav))
# control for the dynamic claim: vectors frozen at a constant hair while the metric hair moves
run('CONTROL_dynamic_metric_qa(v)_vectors_static_q', f11v, prof(f11v, qa), prof(f11v, -qa))
# flat space, A = B = -q(v)/(4 r^2) dv : arbitrary function of time with exactly flat metric
run('Minkowski_A=B=-q(v)/(4r^2)dv', sp.Integer(1), -qav / (4 * r**2), -qav / (4 * r**2))
run('Minkowski_A=-qa(v)/(4r^2),B=-qb(v)/(4r^2) with metric eq9 at M=0', f9v.subs(Mv, 0),
    prof(f9v.subs(Mv, 0), qav), prof(f9v.subs(Mv, 0), qbv))
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v2_substitute_results.json', 'w'), indent=1)
