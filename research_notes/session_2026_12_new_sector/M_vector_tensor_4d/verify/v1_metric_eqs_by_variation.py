"""Verifier, M1/M2: metric field equations obtained by a direct first variation of the covariant Lagrangian
density with respect to EVERY metric component (10 components, perturbation = generic function of all four
coordinates, no symmetry reduction of the perturbation), in ingoing Eddington-Finkelstein coordinates
(v, r, theta, phi).  Background: ds^2 = -f(v,r) dv^2 + 2 dv dr + r^2 dOmega^2,
A = a(v,r) dv + a1(v,r) dr, B = b(v,r) dv + b1(v,r) dr  (generic functions).
Output: E^{mu nu} := (1/sqrt(-g)) delta S / delta g_{mu nu} as differential expressions in f, a, a1, b, b1,
pickled for substitution.  Independent of the builder's reduced action (different chart, different method:
perturbation of each covariant component instead of Euler-Lagrange equations of a reduced ansatz)
and of the paper's calT formula."""
import sys, time, pickle, json
import sympy as sp
from vcore import GeoLin, euler_lagrange_linear, trunc1

t0 = time.time()
v, r, th, ph, eps = sp.symbols('v r theta phi epsilon')
ell, kap = sp.symbols('ell kappa', positive=True)
x = [v, r, th, ph]
f = sp.Function('f')(v, r)
a = sp.Function('a')(v, r); a1 = sp.Function('a1')(v, r)
b = sp.Function('b')(v, r); b1 = sp.Function('b1')(v, r)
phi = sp.Function('varphi')(v, r, th, ph)
g0 = sp.Matrix([[-f, 1, 0, 0], [1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * sp.sin(th)**2]])
g0i = sp.Matrix([[0, 1, 0, 0], [1, f, 0, 0], [0, 0, 1 / r**2, 0], [0, 0, 0, 1 / (r**2 * sp.sin(th)**2)]])
assert sp.simplify(g0 * g0i - sp.eye(4)) == sp.zeros(4, 4)
sq0 = r**2 * sp.sin(th)
A = [a, a1, 0, 0]; B = [b, b1, 0, 0]
E = {}
for m in range(4):
    for n in range(m, 4):
        h = sp.zeros(4, 4)
        h[m, n] = phi; h[n, m] = phi
        G = GeoLin(g0, g0i, h, x, eps)
        parts = {'R': G.R, 'LA': G.LW(A), 'LB': G.LW(B)}
        out = {}
        for key, Lag in parts.items():
            L1 = sp.diff(sp.expand(sq0 * G.sq_rel * Lag), eps).subs(eps, 0)
            el = euler_lagrange_linear(sp.expand(L1), phi, x)
            sym = 1 if m == n else 2
            out[key] = sp.together(sp.expand(el / sq0 / sym))
        E[(m, n)] = out
        print('component', m, n, 'done', round(time.time() - t0, 1)); sys.stdout.flush()
with open('v1_E_metric.pkl', 'wb') as fh:
    pickle.dump(E, fh)
print('seconds', round(time.time() - t0, 1))
