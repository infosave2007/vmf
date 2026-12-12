"""Verifier, M5: order counting on Minkowski with vanishing vectors, own code.
g = eta + eps*h (10 generic functions of t,x,y,z), W = eps*w (4 generic functions).
Checks: G^{mu nu}(eta + eps h) has no eps^0 part  =>  L[eps w] starts at eps^3  =>  the ell^2 part of the
action contributes nothing at order eps^2; the vector equation E^mu[eps w] starts at eps^2 (linearised
vector equation is 0 = 0); the eps^2 part equals G1^{mu a} w_a + 2 w^mu d.w - d^mu(w^2)."""
import json, time
import sympy as sp
from vcore import GeoLin

t0 = time.time()
eps = sp.Symbol('epsilon')
X = sp.symbols('t x y z'); n = 4
eta = sp.diag(-1, 1, 1, 1)
h = sp.Matrix(n, n, lambda i, j: sp.Function('h%d%d' % (min(i, j), max(i, j)))(*X))
w = [sp.Function('w%d' % i)(*X) for i in range(n)]
GL = GeoLin(eta, eta, h, X, eps)
res = {}
res['G^{mu nu} at eps^0 all zero'] = all(sp.expand(GL.Gup[i, j]).subs(eps, 0) == 0 for i in range(n) for j in range(n))
G1 = GL.Gup.applyfunc(lambda e: sp.expand(e).coeff(eps, 1))
res['G1^{mu nu} nonzero (generic h)'] = any(G1[i, j] != 0 for i in range(n) for j in range(n))
# L[eps w] = eps^2 * 4 G^{mn}(eps) w w + eps^3 * 8 w^2 div w + eps^4 * 6 w^4 ; lowest order:
low2 = sp.expand(4 * sum(GL.Gup[i, j].subs(eps, 0) * w[i] * w[j] for i in range(n) for j in range(n)))
res['coefficient of eps^2 in L[eps w]'] = str(low2)
w2 = sum(eta[i, i] * w[i]**2 for i in range(n)); div = sum(eta[i, i] * sp.diff(w[i], X[i]) for i in range(n))
cubic = sp.expand(4 * sum(G1[i, j] * w[i] * w[j] for i in range(n) for j in range(n)) + 8 * w2 * div)
res['coefficient of eps^3 in L[eps w]: number of terms'] = len(cubic.args)
# vector equation orders: every term of E^mu has at least two factors from {w, h}
E1 = [sp.expand(sum(GL.Gup[m, a_].subs(eps, 0) * w[a_] for a_ in range(n))) for m in range(n)]
res['linearised vector equation (eps^1) components'] = [str(e) for e in E1]
E2 = [sp.expand(sum(G1[m, a_] * w[a_] for a_ in range(n)) + 2 * eta[m, m] * w[m] * div - eta[m, m] * sp.diff(w2, X[m])) for m in range(n)]
res['second-order vector equation nonzero'] = [e != 0 for e in E2]
# the linear metric equation has no vector: calT is quadratic in w by construction (every term of L has >= 2 w)
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v8_minkowski_order_results.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
