#!/usr/bin/env python3
"""Verifier step 7: static sector, from the verifier's own reduced action (units ell = 1, rho_c = 1, kappa = 3, eps -> 0, q = w^2 prescribed):
   L = (1/3)(a b + a/b + 2 r a'/b) - a b r^2 [(q-1)^2 + rho] (+ a b r^2 p for the b-variation) + (2 s/3) q' a' (1/b^3 - 1/b)
(1) field equations -> the builder's modified TOV;  (2) first-order exterior corrections dB, dA/A;  (3) weak-field identity
    m(r) [1 + 2 s q'/r] = M_GR(r): the effective gravitational coupling inside any region where 2 s |q'|/r > 1 (nuclei: ~1e34) is changed."""
import json
from pathlib import Path
import sympy as sp
r, s, rs = sp.symbols("r s r_s", positive=True)
a = sp.Function("a")(r); b = sp.Function("b")(r); q = sp.Function("q")(r)
rho, p = sp.symbols("rho p", real=True)
res = {}
ap, bp = a.diff(r), b.diff(r)
Lg = sp.Rational(1, 3) * (a * b + a / b + 2 * r * ap / b) - a * b * r ** 2 * (q - 1) ** 2 + sp.Rational(2, 3) * s * q.diff(r) * ap * (b ** -3 - 1 / b)
# a-variation (matter: -b r^2 rho), b-variation (matter: + a r^2 p)
Ea = sp.diff(Lg, a) - sp.diff(sp.diff(Lg, ap), r) - b * r ** 2 * rho
Eb = sp.diff(Lg, b) + a * r ** 2 * p
B = sp.Function("B")(r); nu = sp.Function("nu")(r)
Ea = Ea.doit().subs(b, B ** sp.Rational(-1, 2)).doit()
Eb = Eb.doit().subs(b, B ** sp.Rational(-1, 2)).subs(a, sp.exp(nu)).doit()
Bp = sp.solve(sp.simplify(Ea), B.diff(r))[0]
nup = sp.solve(sp.simplify(Eb), nu.diff(r))[0]
D = r - s * q.diff(r) * (1 - 3 * B)
Bp_builder = (1 - B - 3 * r ** 2 * (q - 1) ** 2 - 3 * r ** 2 * rho - 2 * s * q.diff(r, 2) * B * (B - 1)) / D
nup_builder = (1 - B - 3 * r ** 2 * (q - 1) ** 2 + 3 * r ** 2 * p) / (2 * B * D)
res["B' equals builder's modified TOV"] = bool(sp.simplify(Bp - Bp_builder) == 0)
res["nu' equals builder's modified TOV"] = bool(sp.simplify(nup - nup_builder) == 0)
# (2) exterior, first order in s^2: bookkeeping s -> t s, q - 1 = -t s r_s^2/(2 r^6); every correction is O(t^2)
tt = sp.symbols("tt")
e = sp.symbols("e")
qv = 1 - tt * s * rs ** 2 / (2 * r ** 6)
dB = sp.Function("dB")(r)
B1 = 1 - rs / r + tt ** 2 * dB
eqB = (B1.diff(r) - Bp_builder.subs(rho, 0).subs(s, tt * s).subs(q, qv).doit().subs(B, B1).doit())
eqB1 = sp.simplify(sp.series(eqB, tt, 0, 3).removeO().coeff(tt, 2))
sol = sp.dsolve(sp.Eq(eqB1, 0), dB)
u = rs / r ** 3
x = rs / r
dBsol = sp.simplify(sol.rhs.subs(sp.Symbol("C1"), 0))
res["dB (C1 = 0)"] = str(sp.factor(dBsol))
res["dB == s^2 u^3 (72 - 67 x)/12"] = bool(sp.simplify(dBsol - s ** 2 * u ** 3 * (72 - 67 * x) / 12) == 0)
nup1 = nup_builder.subs(p, 0).subs(s, tt * s).subs(q, qv).doit().subs(B, 1 - rs / r + tt ** 2 * dBsol)
dnup = sp.simplify(sp.series(nup1, tt, 0, 3).removeO().coeff(tt, 2))
dnu = sp.integrate(sp.simplify(dnup), r)
dnu = sp.simplify(dnu - sp.limit(dnu, r, sp.oo))
xx = sp.Symbol("x", positive=True)
ser = sp.series(sp.simplify((2 * dnu / (s ** 2 * u ** 3)).subs(r, rs / xx)), xx, 0, 3)
res["dA/A / (s^2 u^3) as a series in x = r_s/r (expect 4/3 + 5x/12 + ...)"] = str(ser)
res["horizon shift: dB at x = 1 / (s^2 u^3) (expect 5/12)"] = str(sp.simplify((dBsol / (s ** 2 * u ** 3)).subs(r, rs)))
# (3) weak field: B = 1 - 2 m/r, first order in m and rho, arbitrary q with (q-1)^2 dropped
m = sp.Function("m")(r)
eqm = (B.diff(r) * D - (1 - B - 3 * r ** 2 * rho - 2 * s * q.diff(r, 2) * B * (B - 1))).subs(B, 1 - 2 * e * m / r).doit()
eqm1 = sp.simplify(sp.series(sp.expand(eqm.subs(rho, e * rho)), e, 0, 2).removeO().coeff(e, 1))
ident = sp.simplify(eqm1 + 2 * (sp.diff(m * (1 + 2 * s * q.diff(r) / r), r) - sp.Rational(3, 2) * r ** 2 * rho))
res["weak field: d/dr[m (1 + 2 s q'/r)] = (3/2) r^2 rho  (residual)"] = str(ident)
ell_fm = 2.2016727557685685e18
res["2 s q'/r inside a nucleus: delta(w^2) = 7e-4 over 1 fm (A6), s = 1"] = 2 * 7e-4 * ell_fm ** 2
res["same from the gate alone: delta(w^2) = x^2/2 = 3.2e-5 at n0"] = 2 * 3.2e-5 * ell_fm ** 2
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
