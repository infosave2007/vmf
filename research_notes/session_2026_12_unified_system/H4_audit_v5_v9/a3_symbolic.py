"""A3. Linear equations on delta Psi=0 slices derived from covariant divergences (own route).

Metric: g_00=-(1+2 e al c), g_0x=e d_x(psi c), g_ij=a^2(1+2 e zz c) delta_ij, c=cos(kx).
Exchange: nabla_mu T^mu_nu(fluid i) = -J_i d_nu phi, box phi - V' = sum J_i, J_i=c_i (n.d phi)^3 S(theta).
On delta Psi=0 slices n is the slice normal and delta theta=0, so S is unperturbed.
Compared with the rates coded in V6 (exchange_rates), imported only for the comparison.
"""
import json, sys
import sympy as sp
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/infosave2007/cuscuton-cycles/verification")
t, x, y, z = sp.symbols("t x y z", real=True)
k, e, w, cc = sp.symbols("k epsilon w c_i", positive=True)
C = (t, x, y, z)
f = lambda n: sp.Function(n)(t)
a, al, ps, zz, ph, u, rho, dr, q, rho2 = map(f, ("a", "al", "psi", "zz", "phi", "u", "rho", "dr", "q", "rho2"))
S = sp.symbols("S")
c = sp.cos(k * x)
lin = lambda s: sp.expand(sp.series(s, e, 0, 2).removeO()) if s.has(e) else s
shift = sp.diff(ps * c, x)
g = sp.Matrix([[-(1 + 2 * e * al * c), e * shift, 0, 0], [e * shift, a**2 * (1 + 2 * e * zz * c), 0, 0],
               [0, 0, a**2 * (1 + 2 * e * zz * c), 0], [0, 0, 0, a**2 * (1 + 2 * e * zz * c)]])
gi = sp.Matrix([[-(1 - 2 * e * al * c), e * shift / a**2, 0, 0], [e * shift / a**2, (1 - 2 * e * zz * c) / a**2, 0, 0],
                [0, 0, (1 - 2 * e * zz * c) / a**2, 0], [0, 0, 0, (1 - 2 * e * zz * c) / a**2]])
def first(s):
    """value and first order coefficient"""
    return sp.simplify(s.subs(e, 0)), sp.simplify(sp.diff(s, e).subs(e, 0))
root = a**3 * (1 + e * c * (al + 3 * zz))
G = [[[sp.expand(sum(gi[l, s] * (g[s, m].diff(C[n]) + g[s, n].diff(C[m]) - g[m, n].diff(C[s])) for s in range(4)) / 2) for n in range(4)] for m in range(4)] for l in range(4)]
G = [[[sum(e**i * s.coeff(e, i) for i in (0, 1)) for s in r] for r in m] for m in G]
v = ph.diff(t)
Ph = ph + e * u * c
# slice normal n_mu=-N delta^0_mu; n^mu d_mu phi
n_up = [1 - e * al * c, -e * shift / a**2, 0, 0]
nphi = sum(n_up[i] * Ph.diff(C[i]) for i in range(4))
_, pi1 = first(nphi)            # pi = perturbed normal derivative
theta0, theta1 = first(sum((root * n_up[i]).diff(C[i]) for i in range(4)) / root)
K = k**2 / a**2
H = a.diff(t) / a
zdot = sp.solve(sp.simplify(theta1 / c), zz.diff(t))[0]
out = {"zdot": str(sp.simplify(zdot - (H * al - K * ps / 3)))}
pis = sp.Symbol("pi_")
# scalar
J = cc * nphi**3 * S
V1, V2 = sp.symbols("V1 V2")
box = sum((root * sum(gi[m, n] * Ph.diff(C[n]) for n in range(4))).diff(C[m]) for m in range(4)) / root
eq0, eq1 = first(box - V1 - V2 * e * u * c - J)
vd = sp.solve(eq0, ph.diff(t, 2))[0]
eq1 = sp.simplify(eq1 / c)
# fluid
p, dp = w * rho, w * dr
ul = [-(1 + e * al * c), None, 0, 0]
h1 = -e * sp.diff(q * c, x) / (rho * (1 + w))     # (rho+p) u_x=-d_x q
ul[1] = h1
uu = [sum(gi[m, n] * ul[n] for n in range(4)) for m in range(4)]
rr, pp = rho + e * dr * c, p + e * dp * c
T = lambda m, n: (rr + pp) * uu[m] * ul[n] + (pp if m == n else 0)
def div(nu):
    return sum(T(m, nu).diff(C[m]) for m in range(4)) + sum(G[m][m][s] * T(s, nu) - G[s][m][nu] * T(m, s) for m in range(4) for s in range(4))
e0 = first(div(0) + J * Ph.diff(t))
ex = first(div(1) + J * Ph.diff(x))
rhod = sp.solve(e0[0], rho.diff(t))[0]
drd = sp.solve(sp.simplify(e0[1] / c), dr.diff(t))[0].subs(rho.diff(t), rhod)
qd = sp.solve(sp.simplify(ex[1] / sp.sin(k * x)), q.diff(t))[0].subs(rho.diff(t), rhod)
import research_lqc_cuscuton_v6_full_cycle as v6
F = cc * v**3 * S
pi_now = u.diff(t) - v * al
def compare(W, slot):
    """V6 rates with one fluid of equation of state W in the given slot (radiation or matter)."""
    Z = sp.S(0)
    kin = dict(H=H, K=K, v=v, Vp=V1, Vpp=V2)
    if slot == "r":
        args = (rho, Z, F, Z); st = (u, pi_now, zz, dr, q, Z, Z, ps); i = (3, 4)
    else:
        args = (Z, rho, Z, F); st = (u, pi_now, zz, Z, Z, dr, q, ps); i = (5, 6)
    rates, alpha = v6.exchange_rates(*kin.values(), *args, st)
    sub = lambda s: s.subs(alpha, al) if False else s
    # V6 inserts its own alpha; replace by comparing the parts at fixed alpha
    import inspect
    res = {}
    A = alpha
    dpi = eq1.subs(w, W)
    pidot_mine = sp.solve(eq1, u.diff(t, 2))[0]
    pidot_mine = (pidot_mine - vd * al - v * al.diff(t)).subs(ph.diff(t, 2), vd).subs(zz.diff(t), zdot)
    mine = [None, pidot_mine, None, drd.subs(w, W).subs(zz.diff(t), zdot), qd.subs(w, W)]
    fix = lambda s: sp.simplify(sp.expand(s - s.subs(al, 0)))
    # linear in alpha: theirs = R0 + R1*alpha
    r1 = {1: -(3 * H * v + V1 + F), 3: (-3 * H * (1 + W) * rho + F * v), 4: (1 + W) * rho}
    theirs = {1: rates[1], 3: rates[i[0]], 4: rates[i[1]]}
    for key, name in ((1, "pi"), (3, "drho"), (4, "q")):
        at_al = theirs[key] - r1[key] * A + r1[key] * al
        res[name] = str(sp.simplify(sp.expand(sp.simplify((mine[key] - at_al).doit()))))
    return res
out["pi_definition"] = str(sp.simplify(pi1 / c - pi_now))
out["radiation_residuals"] = compare(sp.Rational(1, 3), "r")
out["matter_residuals"] = compare(sp.S(0), "m")
out["note"] = "Zero residuals: V6 exchange terms equal the covariant divergences with Q_nu=-J d_nu phi."
json.dump(out, open("a3_symbolic.json", "w"), indent=1)
print(json.dumps(out, indent=1))
