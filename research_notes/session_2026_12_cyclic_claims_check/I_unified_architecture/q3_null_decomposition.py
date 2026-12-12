# Q3: is u = (k + l)/sqrt(2), k^2 = l^2 = 0, k.l = -1 a property of a theory or an identity?
# Part A (sympy, abstract inner products): for ANY u with u.u = -1 and ANY s with s.s = +1, u.s = 0,
#   k = (u + s)/sqrt2, l = (u - s)/sqrt2 satisfy all the relations. Converse: any such k, l give u.u = -1.
# Part B (numeric): random Lorentzian metrics, random unit timelike u, 1000 random directions s each.
# Part C: count of freedom: s ranges over a 2-sphere; the boost k -> e^eta k, l -> e^-eta l keeps k.l but changes u.
import json
import sympy as sp
import numpy as np

out = {}
uu, us, ss = sp.symbols('uu us ss')   # u.u, u.s, s.s
kk = sp.Rational(1, 2) * (uu + 2 * us + ss)
ll = sp.Rational(1, 2) * (uu - 2 * us + ss)
kl = sp.Rational(1, 2) * (uu - ss)
sub = {uu: -1, us: 0, ss: 1}
out['A_k.k'] = str(sp.simplify(kk.subs(sub)))
out['A_l.l'] = str(sp.simplify(ll.subs(sub)))
out['A_k.l'] = str(sp.simplify(kl.subs(sub)))
# converse
KK, LL, KL = sp.symbols('KK LL KL')
u2 = sp.Rational(1, 2) * (KK + 2 * KL + LL)
out['A_converse_u.u'] = str(u2.subs({KK: 0, LL: 0, KL: -1}))
# boost freedom: k' = e^eta k, l' = e^-eta l: u'.u' = (0 + 0 + 2 k'.l')/2 = -1 for every eta, u' != u
eta = sp.symbols('eta', real=True)
out['A_boosted_u.u'] = str(sp.simplify(sp.Rational(1, 2) * (2 * sp.exp(eta) * sp.exp(-eta) * (-1))))

rng = np.random.default_rng(20261212)
worst = 0.0
n_metric = 20; n_dir = 1000
for _ in range(n_metric):
    # random Lorentzian metric g = A^T eta A
    A = rng.normal(size=(4, 4))
    while abs(np.linalg.det(A)) < 0.1:
        A = rng.normal(size=(4, 4))
    g = A.T @ np.diag([-1.0, 1, 1, 1]) @ A
    Ainv = np.linalg.inv(A)
    # random unit timelike u: in the orthonormal frame u = (cosh, sinh n)
    chi = rng.uniform(0, 3); n = rng.normal(size=3); n /= np.linalg.norm(n)
    u_f = np.concatenate([[np.cosh(chi)], np.sinh(chi) * n])
    u = Ainv @ u_f
    for _ in range(n_dir):
        # random unit spacelike s orthogonal to u
        v = Ainv @ rng.normal(size=4)
        v = v + (v @ g @ u) * u            # project out u (u.u = -1)
        s = v / np.sqrt(v @ g @ v)
        k = (u + s) / np.sqrt(2); l = (u - s) / np.sqrt(2)
        res = max(abs(k @ g @ k), abs(l @ g @ l), abs(k @ g @ l + 1), np.max(np.abs((k + l) / np.sqrt(2) - u)))
        scale = max(1.0, np.max(np.abs(u))**2 * np.max(np.abs(g)))
        worst = max(worst, res / scale)
out['B_random_test'] = {'metrics': n_metric, 'directions_each': n_dir, 'worst_relative_residual': worst}
out['C_freedom'] = ('for fixed u: s is any point of the unit 2-sphere in the rest space of u: a 2-parameter family of pairs (k,l); '
                    'the relation holds in every spacetime of dimension >= 2 and for every unit timelike field, '
                    'including the 4-velocity of any observer and the normal of any foliation in GR')
out['conclusion'] = 'identity of Lorentzian geometry; it constrains nothing and distinguishes no theory'
json.dump(out, open('q3_null_decomposition.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
