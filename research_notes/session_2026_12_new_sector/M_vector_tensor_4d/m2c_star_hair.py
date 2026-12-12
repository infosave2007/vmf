"""M2: what hair does an object with a regular centre carry?
The vector equations contain only the metric and the vector (matter is minimally coupled to the metric).
Test: for an ARBITRARY static spherically symmetric metric ds^2 = -N(r)^2 f(r) dt^2 + dr^2/f(r) + r^2 dOmega^2
(as inside a star), is the null profile w1 = (r - r f - Qc)/(2 r^2 f), w0 = N f w1 a solution of the vector equations
with constant Qc?  (Qc is the first integral of 2504.13084, eq. consQuant; q_a = 2 Qc.)"""
import json, pickle, sys
import sympy as sp
r = sp.Symbol('r')   # same symbol (no assumptions) as in m1_static_reduced_action.py
ell, kap = sp.symbols('ell kappa', positive=True)
h, k, p, S, a0, a1, b0, b1 = [sp.Function(n)(r) for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']]
E = pickle.load(open('m1_static_EL.pkl', 'rb'))['E']
N = sp.Function('N')(r); f = sp.Function('f')(r); Qc = sp.Symbol('Qc')
out = {}
w1 = (r - r * f - Qc) / (2 * r**2 * f); w0 = N * f * w1
sub = {h: N**2 * f, k: 0, p: 1 / f, S: r, a0: w0, a1: w1, b0: 0, b1: 0}
res = {}
for n in ('a0', 'a1'):
    res[n] = str(sp.factor(sp.simplify(E[n].subs(sub).doit())))
out['null_profile_in_arbitrary_metric_N_f'] = res
print(res); sys.stdout.flush()
# first integral for a general (not necessarily null) vector: Q = r [1 - (1 + r w1)^2 f + r^2 w0^2/(f N^2)]
Qexpr = r * (1 - (1 + r * a1)**2 * f + r**2 * a0**2 / (f * N**2))
out['first_integral_on_null_profile'] = str(sp.simplify(Qexpr.subs({a0: w0, a1: w1})))
# regular centre: w1 ~ -Qc/(2 r^2 f) -> diverges unless Qc = 0
out['w1_near_centre_for_f->1'] = str(sp.series(w1.subs(f, 1 - r**2), r, 0, 1))
out['conclusion'] = ('If both residuals are 0: in any static spherical metric (vacuum or matter) the null vector with constant Qc solves the vector equations; '
                     'the vector is regular at a regular centre (f -> 1) only for Qc = 0. Then A = B (both null with Qc = 0) or A = B = 0, '
                     'the total vector stress tensor vanishes and the star and its exterior are exactly GR.')
# stress tensor cancels for A = B at kappa = 1: check metric equations with A = B generic profile in arbitrary metric equal GR ones
sub2 = {h: N**2 * f, k: 0, p: 1 / f, S: r, a0: w0, a1: w1, b0: w0, b1: w1}
sub0 = {h: N**2 * f, k: 0, p: 1 / f, S: r, a0: 0, a1: 0, b0: 0, b1: 0}
d = {}
for n in ('h', 'k', 'p', 'S'):
    d[n] = str(sp.simplify((E[n].subs(sub2).doit() - E[n].subs(sub0).doit()).subs(kap, 1)))
out['metric_eqs_with_A_eq_B_minus_GR_kappa1'] = d
print(d)
json.dump(out, open('m2c_star_hair_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
