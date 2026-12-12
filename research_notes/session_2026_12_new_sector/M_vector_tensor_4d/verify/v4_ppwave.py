"""Verifier, M5: an exact, everywhere regular, non-spherical solution family that the quadratic action on
Minkowski does not see.  pp-wave: ds^2 = -2 du dv + Hh(u,y,z) du^2 + dy^2 + dz^2,
A = F(u,y,z) du, B = G(u,y,z) du  (both null).  All 10 metric equations (direct variation) and 8 vector equations."""
import sys, time, json
import sympy as sp
from vcore import Geo, GeoLin, euler_lagrange_linear

t0 = time.time()
eps = sp.Symbol('epsilon'); ell = sp.Symbol('ell', positive=True)
u, v, y, z = sp.symbols('u v y z'); x = [u, v, y, z]
Hh = sp.Function('Hh')(u, y, z); F = sp.Function('F')(u, y, z); G = sp.Function('G')(u, y, z)
g0 = sp.Matrix([[Hh, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
g0i = sp.Matrix([[0, -1, 0, 0], [-1, -Hh, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
assert sp.simplify(g0 * g0i - sp.eye(4)) == sp.zeros(4, 4)
geo = Geo(g0, x, simp=sp.simplify)
res = {}
res['vec_A'] = [str(sp.simplify(e)) for e in geo.vec_eq([F, 0, 0, 0])]
res['vec_B'] = [str(sp.simplify(e)) for e in geo.vec_eq([G, 0, 0, 0])]
phi = sp.Function('varphi')(*x)
tot = {}
for m in range(4):
    for n in range(m, 4):
        h = sp.zeros(4, 4); h[m, n] = phi; h[n, m] = phi
        GL = GeoLin(g0, g0i, h, x, eps)
        Lag = GL.R + ell**2 * (GL.LW([F, 0, 0, 0]) - GL.LW([G, 0, 0, 0]))
        L1 = sp.diff(sp.expand(GL.sq_rel * Lag), eps).subs(eps, 0)
        el = euler_lagrange_linear(sp.expand(L1), phi, x)
        tot[(m, n)] = sp.simplify(el / (1 if m == n else 2))
res['metric_eq_generic_H_F_G'] = {str(k): str(val) for k, val in tot.items()}
print(json.dumps(res, indent=1)); sys.stdout.flush()
# solve: H = c ell^2 (F^2 - G^2)
c = sp.Symbol('c')
resid = {k: sp.simplify(val.subs(Hh, c * ell**2 * (F**2 - G**2)).doit()) for k, val in tot.items()}
nz = {str(k): str(sp.factor(val)) for k, val in resid.items() if val != 0}
res['residual_with_H=c*ell^2*(F^2-G^2)'] = nz
sol = sp.solve([val for val in resid.values() if val != 0], c, dict=True)
res['c_solution'] = str(sol)
print(nz, sol)
res['seconds'] = round(time.time() - t0, 1)
json.dump(res, open('v4_ppwave_results.json', 'w'), indent=1)
