"""M1 cross-checks and M4 substitutions, using the Euler-Lagrange equations derived in m1_static_reduced_action.py.
(1) off-shell comparison of own EL equations with the covariant expressions printed in the paper (calT_{mu nu}, SM.4);
(2) mutation tests: each equation reacts to a wrong profile;
(3) kappa != 1 solution, eq. (14);
(4) single-vector parent solution of 2504.13084 (B = 0);
(5) M4: add a mass term and a Maxwell term for A and substitute the Hayward solution."""
import json, pickle, sys, time
import sympy as sp
from sympy.calculus.euler import euler_equations
from m_core import Geo

t0 = time.time()
r, mu, ph, tt = sp.symbols('r mu phi t')
ell, kap = sp.symbols('ell kappa', positive=True)
M, qa, qb = sp.symbols('M q_a q_b', real=True)
h, k, p, S, a0, a1, b0, b1 = fields = [sp.Function(n)(r) for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']]
E = pickle.load(open('m1_static_EL.pkl', 'rb'))['E']
out = {}

# ---------- (1) off-shell comparison with the paper's covariant equations ----------
R = sp.Rational
test = {h: 1 + r / 3 + r**2 / 7, k: R(1, 5) + r / 11, p: 2 + r / 2 + r**3 / 13, S: r + r**2 / 4,
        a0: R(1, 3) + r / 2 + r**2 / 5, a1: R(2, 7) - r / 3 + r**3 / 9, b0: R(1, 4) - r / 6, b1: R(3, 5) + r**2 / 8}
g = sp.Matrix([[-test[h], test[k], 0, 0], [test[k], test[p], 0, 0], [0, 0, test[S]**2 / (1 - mu**2), 0], [0, 0, 0, test[S]**2 * (1 - mu**2)]])
simp = lambda e: sp.cancel(sp.together(e))
geo = Geo([tt, r, mu, ph], g, simp=simp)
A = [test[a0], test[a1], 0, 0]; B = [test[b0], test[b1], 0, 0]
TA = geo.Tcal(A); TB = geo.Tcal(B)
Edn = geo.Gdn - ell**2 * (TA - kap * TB)        # paper: G_{mu nu} - ell^2 (calT[A] - kappa calT[B]) = 0
Eup = geo.gi * Edn * geo.gi
sq = sp.sqrt(test[h] * test[p] + test[k]**2) * test[S]**2
# own EL: E_x = dL/dx, with L = sqrt(-g) Lagr.  Expected: dS = -sqrt(-g) Eup^{mu nu} d g_{mu nu}
exp = {'h': sq * Eup[0, 0],                       # g_tt = -h
       'k': -2 * sq * Eup[0, 1],
       'p': -sq * Eup[1, 1],
       'S': -sq * (Eup[2, 2] * 2 * test[S] / (1 - mu**2) + Eup[3, 3] * 2 * test[S] * (1 - mu**2))}
VA = geo.vec_eq(A); VB = geo.vec_eq(B)
exp.update({'a0': 8 * ell**2 * sq * VA[0], 'a1': 8 * ell**2 * sq * VA[1], 'b0': -8 * kap * ell**2 * sq * VB[0], 'b1': -8 * kap * ell**2 * sq * VB[1]})
cmp = {}
pts = [R(3, 2), R(7, 3), R(5, 1)]
numsub = {ell: R(6, 5), kap: R(7, 10), mu: R(1, 3)}
for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']:
    own = E[n].subs(test).doit()
    rel = []
    for x in pts:
        o_ = sp.N(own.subs(numsub).subs(r, x), 40); e_ = sp.N(exp[n].subs(numsub).subs(r, x), 40)
        rel.append(float(abs(o_ - e_) / max(abs(o_), abs(e_))))
    cmp[n] = {'max_relative_difference_at_3_points': max(rel), 'own_at_r=3/2': str(sp.N(own.subs(numsub).subs(r, pts[0]), 15)),
              'paper_at_r=3/2': str(sp.N(exp[n].subs(numsub).subs(r, pts[0]), 15)), 'difference': '0' if max(rel) < 1e-30 else 'nonzero'}
    print('offshell', n, cmp[n]); sys.stdout.flush()
out['offshell_own_EL_vs_paper_covariant'] = cmp
out['offshell_all_agree'] = all(v['difference'] == '0' for v in cmp.values())
print('off-shell agreement:', out['offshell_all_agree'], round(time.time() - t0, 1)); sys.stdout.flush()


def substitute(fexpr, a0e, a1e, b0e, b1e, extra=None, eqs=E, hh=None, pp=None, numeric=False):
    sub = {h: fexpr if hh is None else hh, k: sp.Integer(0), p: (1 / fexpr) if pp is None else pp, S: r, a0: a0e, a1: a1e, b0: b0e, b1: b1e}
    o = {}
    for name, e in eqs.items():
        vv = e.subs(sub).doit()
        if extra:
            vv = vv.subs(extra)
        o[name] = vv if numeric else sp.factor(sp.simplify(vv))
    return o


fH = 1 - 2 * M * r**2 / (r**3 + 2 * M * ell**2)
aH = (r - r * fH - M / 2) / (2 * r**2); bH = (r - r * fH + M / 2) / (2 * r**2)
# ---------- (2) mutation tests ----------
mut = {}
PT = {M: R(7, 5), ell: R(6, 5), r: R(23, 10)}
def flag(o):
    return {n: ('0' if abs(sp.N(v.subs(PT), 30)) < sp.Float(10)**-25 else 'nonzero') for n, v in o.items()}
mut['unmutated Hayward (control)'] = flag(substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, numeric=True))
mut['a1 doubled'] = flag(substitute(fH, aH, 2 * aH / fH, bH, bH / fH, {kap: 1}, numeric=True))
mut['a0 times (1+1/r)'] = flag(substitute(fH, aH * (1 + 1 / r), aH / fH, bH, bH / fH, {kap: 1}, numeric=True))
mut['g_tt times (1+M/r)'] = flag(substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, hh=fH * (1 + M / r), numeric=True))
mut['outgoing: a1 = -a/f, b1 = -b/f'] = flag(substitute(fH, aH, -aH / fH, bH, -bH / fH, {kap: 1}, numeric=True))
mut['mixed: a1 = +a/f, b1 = -b/f'] = flag(substitute(fH, aH, aH / fH, bH, -bH / fH, {kap: 1}, numeric=True))
mut['time reversed: a0 -> -a, a1 = +a/f, same for B'] = flag(substitute(fH, -aH, aH / fH, -bH, bH / fH, {kap: 1}, numeric=True))
out['mutation_tests'] = mut
print('mutations', json.dumps(mut, indent=1)); sys.stdout.flush()

# ---------- (3) kappa != 1 solution, eq. (14), q_b = -q_a/sqrt(kappa) ----------
sk = sp.Symbol('s', positive=True)     # s = sqrt(kappa)
Q = qa * ell**2 * (1 + sk) / (2 * M**3); lam = (1 - sk**2) * ell**2 / M**2
f14 = 1 - M * Q / (r * lam) - r**2 / (2 * lam * M**2) * (1 - sp.sqrt((1 + 2 * M**3 * Q / r**3)**2 - 8 * lam * M**3 / r**3))
a14 = (r - r * f14 - qa / 2) / (2 * r**2); b14 = (r - r * f14 + qa / sk / 2) / (2 * r**2)
o = substitute(f14, a14, a14 / f14, b14, b14 / f14, {kap: sk**2}, numeric=True)
num = {}
for n, vv in o.items():
    val = sp.N(vv.subs({M: R(7, 5), qa: R(9, 10), ell: R(6, 5), sk: R(4, 5), r: R(23, 10)}), 30)
    num[n] = str(val)
out['kappa_ne_1_solution_eq14_residuals_at_test_point'] = num
print('kappa!=1:', num); sys.stdout.flush()

# ---------- (4) single-vector parent solution (2504.13084, eq. sol1), alpha = -ell^2 for A, B = 0 ----------
Qh, c = sp.symbols('Q c', real=True)
alpha = -ell**2
f1 = 1 - 2 * (M - Qh) / r + r**2 / (2 * alpha) * (1 - sp.sqrt(1 + 8 * alpha * Qh / r**3))
g1 = (1 - f1) / (2 * r) - (M - Qh) / r**2
o = substitute(f1, g1, g1 / f1, sp.Integer(0), sp.Integer(0), {kap: 1}, numeric=True)
num = {n: str(sp.N(vv.subs({M: R(7, 5), Qh: R(1, 10), ell: R(3, 5), r: R(23, 10)}), 30)) for n, vv in o.items()}
out['single_vector_parent_solution_c0_residuals_at_test_point'] = num
print('parent solution (c=0):', num); sys.stdout.flush()
# is the single-vector metric regular at r -> 0 ? leading behaviour
out['single_vector_metric_small_r'] = str(sp.series(f1.subs({M: Qh}), r, 0, 1)) + '   (case Q = M; f -> 1 - sqrt(2 Q r)/ell*... not 1 + O(r^2))'

# ---------- (5) M4: mass term and Maxwell term for A ----------
mA, beta, Nn = sp.symbols('m_A beta N_A', positive=True)
sqrtg = sp.sqrt(h * p + k**2) * S**2
W2 = (-p * a0**2 + 2 * k * a0 * a1 + h * a1**2) / (h * p + k**2)
L_mass = -sqrtg * Nn * mA**2 * W2 / 2                           # N_A: unknown normalisation of A relative to a canonical field
L_max = sqrtg * beta * sp.diff(a0, r)**2 / (2 * (h * p + k**2))  # = -(beta/4) sqrt(-g) F_{mu nu} F^{mu nu}
Em = {str(f_.func): (e.lhs - e.rhs) for f_, e in zip(fields, euler_equations(L_mass, fields, r))}
Ex = {str(f_.func): (e.lhs - e.rhs) for f_, e in zip(fields, euler_equations(L_max, fields, r))}
om = substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, eqs=Em)
ox = substitute(fH, aH, aH / fH, bH, bH / fH, {kap: 1}, eqs=Ex)
out['M4_mass_term_residuals_on_Hayward'] = {n: str(vv) for n, vv in om.items()}
out['M4_maxwell_term_residuals_on_Hayward'] = {n: str(vv) for n, vv in ox.items()}
print('mass term residuals:', out['M4_mass_term_residuals_on_Hayward']); print('Maxwell residuals:', out['M4_maxwell_term_residuals_on_Hayward']); sys.stdout.flush()
# size of the mass residual relative to the individual terms of the vector equation that cancel on the solution.
# radial component of own covariant vector equation, term by term, on Hayward in (t,r) chart:
gH = sp.Matrix([[-fH, 0, 0, 0], [0, 1 / fH, 0, 0], [0, 0, r**2 / (1 - mu**2), 0], [0, 0, 0, r**2 * (1 - mu**2)]])
geoH = Geo([tt, r, mu, ph], gH, simp=sp.simplify)
AH = [aH, aH / fH, 0, 0]
Wu = geoH.up(AH); D = geoH.dcov(AH); dv = sp.simplify(geoH.div(AH))
terms = {'3 W^2 W^r': sp.simplify(3 * geoH.sq(AH) * Wu[1]),
         'W_a G^{r a}': sp.simplify(sum(geoH.Gup[1, a_] * AH[a_] for a_ in range(4))),
         '2 W^r div W': sp.simplify(2 * Wu[1] * dv),
         '-2 W_a nabla^r W^a': sp.simplify(-2 * sum(geoH.gi[1, 1] * D[1, a_] * Wu[a_] for a_ in range(4)))}
out['vector_eq_radial_terms_on_Hayward'] = {kk: str(sp.factor(vv)) for kk, vv in terms.items()}
out['vector_eq_radial_sum'] = str(sp.simplify(sum(terms.values())))
out['A_norm_on_Hayward'] = str(sp.simplify(geoH.sq(AH)))
out['A_upper_components_(t,r)'] = [str(sp.simplify(x)) for x in Wu[:2]]
big = sp.simplify(terms['2 W^r div W'])
ratio = sp.simplify((mA**2 * Wu[1] / 8) / big)        # mass residual (N_A = ell^2, i.e. term  -ell^2 m^2 W^2/2 next to ell^2 L[W]) over one term
out['ratio_mass_residual_over_term_(N_A=ell^2)'] = str(sp.factor(ratio))
out['ratio_large_r_limit'] = str(sp.limit(ratio / r**6, r, sp.oo)) + ' * r^6'
print(out['vector_eq_radial_terms_on_Hayward'], out['vector_eq_radial_sum'], out['A_norm_on_Hayward'], out['A_upper_components_(t,r)'])
print('ratio:', out['ratio_mass_residual_over_term_(N_A=ell^2)'], '| large r:', out['ratio_large_r_limit'])
# numbers: m_A = 782.6 MeV -> inverse Compton length, M = 3,10,30 Msun, r = r_plus and r = 10 r_plus
hbarc = 197.3269804  # MeV fm
mu_inv_fm = 782.6 / hbarc
lam_km = (1 / mu_inv_fm) * 1e-18
Msun_km = 1.4766250382504018
rows = []
for m_ in (3, 10, 30):
    Mk = m_ * Msun_km
    for rr in (2 * Mk, 20 * Mk):
        val = float(ratio.subs({M: Mk, ell: 2.2017, r: rr, mA: 1 / lam_km}))
        rows.append({'M_Msun': m_, 'r_km': rr, 'ratio': val})
out['compton_length_fm'] = 1 / mu_inv_fm
out['ratio_numbers'] = rows
print('Compton length fm', 1 / mu_inv_fm, rows)
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open('m1b_crosschecks_results.json', 'w'), indent=1, default=str)
