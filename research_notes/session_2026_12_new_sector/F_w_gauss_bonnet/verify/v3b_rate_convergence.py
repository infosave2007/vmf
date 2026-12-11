#!/usr/bin/env python3
"""Growth rate versus m/sqrt(Z-1): frozen-coefficient eigenvalues of the exact linearised KS system and convergence as eps -> 0
(the physical eps is 4e-38; the toy runs in v3 use 1e-3, where corrections O(s^2 u^3 / eps-independent terms) are not negligible at large Z)."""
import json, math
from pathlib import Path
import numpy as np, sympy as sp
import importlib.util, sys
KAP = 3.0
A, B, w, vA, vB, vw, N = sp.symbols("A B w vA vB vw N", real=True)
eps_s, s_s = sp.symbols("eps s", positive=True)
f = -s_s * w ** 2 / 12
L = (-2 * (2 * vA * B * vB + A * vB ** 2) / N + 2 * N * A) / (2 * KAP) + A * B ** 2 * (eps_s * vw ** 2 / (2 * N) - N * (w ** 2 - 1) ** 2) - sp.diff(f, w) * vw * 8 * vA * (vB ** 2 / N ** 2 + 1) / N
qs, vs = [A, B, w], [vA, vB, vw]
L1 = L.subs(N, 1)
Mmat = sp.Matrix(3, 3, lambda i, j: sp.diff(L1, vs[i], vs[j]))
Force = sp.Matrix([sp.diff(L1, qs[i]) - sum(sp.diff(L1, vs[i], qs[j]) * vs[j] for j in range(3)) for i in range(3)])
acc = Mmat.LUsolve(Force)
rhs = sp.Matrix(vs + list(acc))
Y = qs + vs
J = rhs.jacobian(Y)
J_f = sp.lambdify(Y + [eps_s, s_s], J, "numpy")
res = []
Mbh, s = 6.706, 1.0
for Ztar in (3.0, 30.0, 300.0):
    for eps in (1e-3, 1e-5, 1e-7, 1e-9):
        u0 = math.sqrt(Ztar * eps / 8)
        T0 = (2 * Mbh / u0) ** (1 / 3)
        MM = Mbh
        if T0 > 1.9 * Mbh:           # keep the point under the horizon by taking a larger hole with the same u
            MM = (0.5 / u0) ** 0.5 * 1.2  # u at T = 0.83 * 2M: u = 2M/T^3
            T0 = (2 * MM / u0) ** (1 / 3)
        h = 2 * MM / T0 - 1
        g0 = s * 48 * MM ** 2 / T0 ** 6 / 24
        w0 = math.sqrt(1 - g0)
        y0 = [math.sqrt(h), T0, w0, MM / T0 ** 2, -math.sqrt(h), (6 * g0 / T0) / (2 * w0) * (-math.sqrt(h))]
        ev = np.linalg.eigvals(np.array(J_f(*y0, eps, s), dtype=float))
        gmax = float(max(ev.real))
        Z = (2 / 3) * s ** 2 * w0 ** 2 * (48 * MM ** 2 / T0 ** 6) / eps
        pred = math.sqrt(8 * w0 ** 2 / eps / (Z - 1))
        res.append({"Z": Z, "eps": eps, "u": u0, "M": MM, "T0/2M": T0 / (2 * MM), "max Re eigenvalue (exact linearisation)": gmax, "m/sqrt(Z-1)": pred, "ratio": gmax / pred})
        print(res[-1])
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
