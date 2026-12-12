# Verifier, Q3. Route different from the checker (sympy with u and s as inputs):
#  (a) coordinate-free algebra: given unit timelike u, the set of ALL pairs (k, l) with k^2 = l^2 = 0, k.l = -1, k + l = sqrt2 u;
#  (b) explicit construction in an orthonormal frame by random Lorentz boosts, and a completeness test:
#      random null pairs with k.l = -1 are generated first, u is DERIVED from them, and then recovered from u by the direction on the sphere;
#  (c) the same for the 4-velocity of a circular geodesic in Schwarzschild (an ordinary GR observer, no extra field).
import json, math
import numpy as np
import sympy as sp
out = {}
# (a) algebra with symbols for the scalar products only (no coordinates, any metric, any dimension)
uu, uk, kk = sp.symbols('uu uk kk')        # u.u, u.k, k.k
# l := sqrt2 u - k
ll = 2 * uu - 2 * sp.sqrt(2) * uk + kk
kl = sp.sqrt(2) * uk - kk
sol = sp.solve([sp.Eq(kk, 0), sp.Eq(ll.subs(kk, 0), 0), sp.Eq(kl.subs(kk, 0), -1)], [uu, uk], dict=True)
out['a_conditions_on_u_and_k'] = str(sol)   # expect u.u = -1, u.k = -1/sqrt2
out['a_reading'] = ('k^2 = l^2 = 0 and k.l = -1 with l = sqrt2 u - k hold if and only if u.u = -1 and u.k = -1/sqrt2 (and k null). '
                    'So the decompositions of a GIVEN unit timelike u are in one-to-one correspondence with null k on the section u.k = -1/sqrt2 of the light cone: '
                    'a sphere S^(d-2) (S^2 in 4D). No field equation enters.')
# (b) numeric: orthonormal frame, eta = diag(-1,1,1,1)
rng = np.random.default_rng(20261212)
eta = np.diag([-1.0, 1, 1, 1])
def dot(a, b): return a @ eta @ b
def boost(v):
    v = np.asarray(v); b2 = v @ v; g = 1 / math.sqrt(1 - b2)
    L = np.eye(4); L[0, 0] = g; L[0, 1:] = g * v; L[1:, 0] = g * v
    L[1:, 1:] += (g - 1) * np.outer(v, v) / b2
    return L
worst_fwd = 0.0; worst_back = 0.0; n = 0
for _ in range(20000):
    # forward: random unit timelike u (random boost of (1,0,0,0)), random direction n on S^2 in the rest frame of u
    v = rng.normal(size=3); v *= rng.uniform(0, 0.999) / np.linalg.norm(v)
    L = boost(v); u = L @ np.array([1.0, 0, 0, 0])
    nd = rng.normal(size=3); nd /= np.linalg.norm(nd)
    s = L @ np.concatenate([[0.0], nd])
    k = (u + s) / math.sqrt(2); l = (u - s) / math.sqrt(2)
    sc = max(1.0, u[0]**2)
    worst_fwd = max(worst_fwd, abs(dot(k, k)) / sc, abs(dot(l, l)) / sc, abs(dot(k, l) + 1) / sc, abs(dot(u, u) + 1) / sc)
    # backward (completeness): random future null k, l normalised to k.l = -1; derived u must be unit timelike, and s = (k-l)/sqrt2 unit spacelike orthogonal to u
    a = rng.normal(size=3); a /= np.linalg.norm(a); b = rng.normal(size=3); b /= np.linalg.norm(b)
    k2 = rng.uniform(0.1, 10) * np.concatenate([[1.0], a]); l2 = np.concatenate([[1.0], b])
    kl2 = dot(k2, l2)
    if abs(kl2) < 1e-6: continue
    l2 = l2 * (-1 / kl2)
    u2 = (k2 + l2) / math.sqrt(2); s2 = (k2 - l2) / math.sqrt(2)
    sc2 = max(1.0, u2[0]**2)
    worst_back = max(worst_back, abs(dot(u2, u2) + 1) / sc2, abs(dot(s2, s2) - 1) / sc2, abs(dot(u2, s2)) / sc2)
    n += 1
out['b_forward_worst_residual'] = worst_fwd
out['b_backward_worst_residual'] = worst_back
out['b_trials'] = n
# (c) circular geodesic observer in Schwarzschild, exact sympy
r, M = sp.symbols('r M', positive=True)
f = 1 - 2 * M / r
g = sp.diag(-f, 1 / f, r**2, r**2)       # theta = pi/2
Om = sp.sqrt(M / r**3)
ut = 1 / sp.sqrt(1 - 3 * M / r)
u = sp.Matrix([ut, 0, 0, ut * Om])
# two different unit spacelike vectors orthogonal to u: radial, and polar
s_r = sp.Matrix([0, sp.sqrt(f), 0, 0]); s_th = sp.Matrix([0, 0, 1 / r, 0])
res = {}
for name, s in (('radial', s_r), ('polar', s_th)):
    k = (u + s) / sp.sqrt(2); l = (u - s) / sp.sqrt(2)
    res[name] = [str(sp.simplify((k.T * g * k)[0])), str(sp.simplify((l.T * g * l)[0])), str(sp.simplify((k.T * g * l)[0])), str(sp.simplify((u.T * g * u)[0]))]
out['c_circular_orbit_observer [k.k, l.l, k.l, u.u]'] = res
out['c_reading'] = 'the 4-velocity of a planet in GR decomposes in the same way, with two different pairs shown: the relation selects no theory'
json.dump(out, open('v3_null.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
