"""Verifier:
 (a) off-shell comparison: my variation E_LA^{mu nu} (v1, all 10 components, generic f(v,r), a(v,r), a1(v,r))
     against the paper's calT_{mu nu}[W] (SM.3) as transcribed by the builder in m_core.Geo.Tcal
     (the transcription is the builder's; the comparison checks formula SM.3 by a route that is neither the
     builder's reduced action nor a symmetric-ansatz Euler-Lagrange system).
 (b) solution (14) of the paper for kappa != 1 with q_b = -q_a/sqrt(kappa): all my equations, numerically at
     several points with 60 digits, and the kappa -> generic check of the vector equation."""
import sys, time, json, pickle, importlib.util, os
import sympy as sp

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('builder_core', os.path.join(here, '..', 'm_core.py'))
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
from vcore import Geo

v, r, th, ph = sp.symbols('v r theta phi'); x = [v, r, th, ph]
ell, kap = sp.symbols('ell kappa', positive=True)
fF = sp.Function('f')(v, r); aF = sp.Function('a')(v, r); a1F = sp.Function('a1')(v, r)
bF = sp.Function('b')(v, r); b1F = sp.Function('b1')(v, r)
E = pickle.load(open('v1_E_metric.pkl', 'rb'))
res = {}

# (a) explicit non-solution test functions (rational, time dependent)
ftest = 1 - 2 / r + (v + 3) / (r**2 + 5) + v**2 / (7 * r**3)
atest = (2 + v) / r + r / (3 + v**2) + sp.Rational(1, 5)
a1test = 1 / (r + 2) + v * r / 11
g = sp.Matrix([[-ftest, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]])
canc = lambda e: sp.cancel(sp.together(e))
bgeo = bc.Geo(x, g, simp=canc)
Tdn = bgeo.Tcal([atest, a1test, 0, 0])
Tup = (bgeo.gi * Tdn * bgeo.gi)
pts = [{v: sp.Rational(1, 3), r: sp.Rational(7, 2), th: sp.Rational(9, 10)},
       {v: sp.Rational(-2, 5), r: sp.Rational(13, 5), th: sp.Rational(1, 2)}]
cmpres = {}
worst = 0
for (m, n), d in E.items():
    mine = d['LA'].subs({fF: ftest, aF: atest, a1F: a1test}).doit()
    for i, p in enumerate(pts):
        a_ = sp.N(mine.subs(p), 40); b_ = sp.N(Tup[m, n].subs(p), 40)
        dif = abs(a_ - b_)
        scale = max(abs(a_), abs(b_), sp.Float(1e-30))
        cmpres['%s%s_pt%d' % ('vrtp'[m], 'vrtp'[n], i)] = [str(sp.N(a_, 15)), str(sp.N(b_, 15)), str(sp.N(dif / scale, 3))]
        worst = max(worst, dif / scale)
res['offshell_my_variation_vs_paper_calT_upper'] = cmpres
res['offshell_worst_relative_difference'] = str(sp.N(worst, 3))
print('(a) worst rel diff', sp.N(worst, 3), round(time.time() - t0, 1))
print(json.dumps(cmpres, indent=0)[:1500]); sys.stdout.flush()

# (b) kappa != 1
M, qa = sp.symbols('M q_a', positive=True)
Q = qa * ell**2 * (1 + sp.sqrt(kap)) / (2 * M**3); lam = (1 - kap) * ell**2 / M**2
f14 = 1 - M * Q / (r * lam) - r**2 / (2 * lam * M**2) * (1 - sp.sqrt((1 + 2 * M**3 * Q / r**3)**2 - 8 * lam * M**3 / r**3))
prof = lambda fe, q: (r - r * fe - q / 2) / (2 * r**2)
qb = -qa / sp.sqrt(kap)
sub = {fF: f14, aF: prof(f14, qa), a1F: 0, bF: prof(f14, qb), b1F: 0}
vals = {M: sp.Rational(3, 2), qa: sp.Rational(4, 5), ell: sp.Rational(7, 10), kap: sp.Rational(9, 16)}
out = {}
for rv in (sp.Rational(5, 2), sp.Rational(1, 3), 7):
    worst = 0
    for (m, n), d in E.items():
        tot = (d['R'] + ell**2 * (d['LA'] - kap * d['LB'])).subs(sub).doit()
        val = sp.N(tot.subs(vals).subs({r: rv, th: sp.Rational(9, 10)}), 60)
        worst = max(worst, abs(val))
    geo = Geo(sp.Matrix([[-f14, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]]).subs(vals), x)
    for W in ([prof(f14, qa).subs(vals), 0, 0, 0], [prof(f14, qb).subs(vals), 0, 0, 0]):
        for e in geo.vec_eq(W):
            worst = max(worst, abs(sp.N(e.subs({r: rv, th: sp.Rational(9, 10)}), 60)))
    out['r=%s' % rv] = str(sp.N(worst, 5))
res['kappa!=1_solution14_max_abs_residual_all_18_equations'] = out
# control: same f14 but kappa = 1 in the action
worst = 0
for (m, n), d in E.items():
    tot = (d['R'] + ell**2 * (d['LA'] - d['LB'])).subs(sub).doit()
    worst = max(worst, abs(sp.N(tot.subs(vals).subs({r: sp.Rational(5, 2), th: sp.Rational(9, 10)}), 60)))
res['CONTROL_solution14_in_kappa=1_action_max_residual'] = str(sp.N(worst, 5))
print('(b)', out, 'control', res['CONTROL_solution14_in_kappa=1_action_max_residual'])
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v7_offshell_and_kappa_results.json', 'w'), indent=1)
