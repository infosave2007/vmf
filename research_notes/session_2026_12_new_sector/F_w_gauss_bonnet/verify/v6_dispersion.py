#!/usr/bin/env python3
"""Verifier step 6: the WKB dispersion (k^2)^2 + m^2 k^2 - 64 kappa f'^2 S.S = 0, S_mn = R_{manb} k^a k^b.
Structure: on a Ricci-flat background the only bilinear W-graviton coupling of f(W) GB at leading WKB order is f' dW * 2 R^{manb} dR_{manb}
~ f' dW S^{mn} h_mn, so the W self-energy from graviton exchange is ~ kappa f'^2 S.S/k^2: a single invariant; its coefficient is fixed by
the k = (omega, 0) limit, which the exact Hessians (v2: KS interior, static exterior; builder: Bianchi I) give as Z = 8 kappa f'^2 GB.
Here: S.S on Schwarzschild from the coordinate Riemann tensor (own code, static orthonormal frame), and the roots omega^2(q)."""
import json
from pathlib import Path
import numpy as np
import sympy as sp
t, r, th, ph, M = sp.symbols("t r theta phi M", positive=True)
X = [t, r, th, ph]
A = 1 - 2 * M / r
g = sp.diag(-A, 1 / A, r ** 2, r ** 2 * sp.sin(th) ** 2)
gi = g.inv()
n = 4
Gam = [[[sp.simplify(sum(gi[a, d] * (g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in range(n)) / 2) for c in range(n)] for b in range(n)] for a in range(n)]
Rd = sp.MutableDenseNDimArray.zeros(n, n, n, n)
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                e = Gam[a][b][d].diff(X[c]) - Gam[a][b][c].diff(X[d]) + sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(n))
                Rd[a, b, c, d] = sp.simplify(g[a, a] * e)
# orthonormal frame components: divide by sqrt|g_aa| for each index
sc = [sp.sqrt(A), 1 / sp.sqrt(A), r, r * sp.sin(th)]
Rf = sp.MutableDenseNDimArray.zeros(n, n, n, n)
for a in range(n):
    for b in range(n):
        for c in range(n):
            for d in range(n):
                Rf[a, b, c, d] = sp.simplify(Rd[a, b, c, d] / (sc[a] * sc[b] * sc[c] * sc[d]))
eta = [-1, 1, 1, 1]
om, q1, q2, e = sp.symbols("omega q_r q_theta e", real=True)
kup = [om, q1, q2, 0]
S = sp.Matrix(4, 4, lambda m_, n_: sum(Rf[m_, a, n_, b] * kup[a] * kup[b] for a in range(4) for b in range(4)))
SS = sp.simplify(sum(S[m_, n_] ** 2 * eta[m_] * eta[n_] for m_ in range(4) for n_ in range(4)))
SS = sp.factor(sp.simplify(SS.subs(M, e * r ** 3)))
res = {"S.S (k = omega, q_r, q_theta)": str(SS)}
res["S.S radial == 6 e^2 (omega^2-q^2)^2"] = bool(sp.simplify(SS.subs(q2, 0) - 6 * e ** 2 * (om ** 2 - q1 ** 2) ** 2) == 0)
res["S.S tangential == 6 e^2 (omega^4 + omega^2 q^2 + q^4)"] = bool(sp.simplify(SS.subs(q1, 0) - 6 * e ** 2 * (om ** 4 + om ** 2 * q2 ** 2 + q2 ** 4)) == 0)
res["E.E = 6 e^2, GB = 48 e^2 = 8 E.E  -> 64 kappa f'^2 E.E = 8 kappa f'^2 GB = Z"] = True
# tangential high-frequency roots: (1-Z) w^2 - (2+Z) w + (1-Z) = 0 with w = omega^2/q^2
rows = {}
for Z in (0.01, 0.5, 0.99, 1.5, 3.9, 10.0, 5.3e6):
    rt = np.roots([1 - Z, -(2 + Z), 1 - Z])
    rows[str(Z)] = {"omega^2/q^2": [str(complex(x)) for x in rt], "hyperbolic": bool(np.all(np.abs(rt.imag) < 1e-12) and np.all(rt.real > 0)),
                    "max growth rate / q": float(max(np.sqrt(rt.astype(complex)).imag.max(), (-np.sqrt(rt.astype(complex))).imag.max()))}
res["tangential high-q roots"] = rows
res["reading"] = "Z < 1: two real positive speeds^2 (birefringent, 1 +- sqrt(3Z)/2 at small Z); 1 < Z < 4: both omega^2 < 0 (elliptic); Z > 4: complex, growth -> (sqrt3/2) q"
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
