"""M2: first integral of the vector equations in an arbitrary static spherical metric (own check of 2504.13084 eq. consQuant).
Q = r [1 - (1 + r w1)^2 f + r^2 w0^2/(f N^2)].  Claim to test: dQ/dr = c * [ E_w0 * (f N (1 + r w1))/w0 + E_w1 * r/(N f) ]
with a constant c, for arbitrary N(r), f(r), w0(r), w1(r).  Then Q is conserved in r on the vector equations alone
(inside matter too), and regular fields at a regular centre force Q = 0."""
import json, pickle
import sympy as sp
r = sp.Symbol('r')
ell, kap = sp.symbols('ell kappa', positive=True)
h, k, p, S, a0, a1, b0, b1 = [sp.Function(n)(r) for n in ['h', 'k', 'p', 'S', 'a0', 'a1', 'b0', 'b1']]
E = pickle.load(open('m1_static_EL.pkl', 'rb'))['E']
N = sp.Function('N', positive=True)(r); f = sp.Function('f', positive=True)(r)
w0 = sp.Function('w0')(r); w1 = sp.Function('w1')(r)
sub = {h: N**2 * f, k: 0, p: 1 / f, S: r, a0: w0, a1: w1, b0: 0, b1: 0}
Ea0 = sp.simplify(E['a0'].subs(sub).doit()); Ea1 = sp.simplify(E['a1'].subs(sub).doit())
Q = r * (1 - (1 + r * w1)**2 * f + r**2 * w0**2 / (f * N**2))
dQ = sp.diff(Q, r)
comb = Ea0 * (f * N * (1 + r * w1)) / w0 + Ea1 * r / (N * f)
ratio = sp.simplify(dQ / comb)
out = {'dQ_over_combination': str(ratio), 'is_constant': bool(ratio.free_symbols <= {ell})}
out['E_a0_reduced'] = str(sp.factor(Ea0)); out['E_a1_reduced'] = str(sp.factor(Ea1))
out['conclusion'] = ('If the ratio is a constant: Q is a first integral of the vector equations alone in any static spherical metric. '
                     'For bounded w0, w1 at a regular centre Q = lim r*(...) = 0. In the paper profile q = 2 Q, so a regular star has q_a = q_b = 0; '
                     'with q_a = q_b = 0 the vacuum exterior of eq. (9) is exactly Schwarzschild.')
json.dump(out, open('m2d_first_integral_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
