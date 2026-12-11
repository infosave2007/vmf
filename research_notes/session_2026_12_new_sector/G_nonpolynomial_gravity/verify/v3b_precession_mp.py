#!/usr/bin/env python3
"""Verifier: precession ratio with 50-digit arithmetic (double precision was not enough in v3), own quadrature (Gauss-Chebyshev
nodes) and own derivation of the leading formula  d(omega)/d(omega)_GR = -(4 + e^2) ell^2/p^2  (Landau perturbation of U = 2 M^2 ell^2/r^4)."""
import json
import mpmath as mp
mp.mp.dps = 50
def prec(G, M, ell, a, e, N=600):
    f = lambda r: 1 - r * r / ell ** 2 * G(2 * M * ell ** 2 / r ** 3)
    r1, r2 = a * (1 + e), a * (1 - e)
    u1, u2 = 1 / r1, 1 / r2
    f1, f2 = f(r1), f(r2)
    L2 = (f2 - f1) / (f1 * u1 ** 2 - f2 * u2 ** 2)
    E2 = f1 * (1 + L2 * u1 ** 2)
    tot = mp.mpf(0)
    for k in range(N):
        chi = mp.pi * (2 * k + 1) / (2 * N)
        uu = (u1 + u2) / 2 + (u2 - u1) / 2 * mp.cos(chi)
        P = (E2 - f(1 / uu) * (1 + L2 * uu ** 2)) / L2
        tot += 1 / mp.sqrt(P / ((uu - u1) * (u2 - uu)))
    return 2 * tot * mp.pi / N - 2 * mp.pi
GR = lambda u: u
GH = lambda u: u / (1 + u)
GC = lambda u: u * (1 - u)
out = {}
for nm, M, ell, a, e in (("exaggerated", mp.mpf(1), mp.mpf(30), mp.mpf(10000), mp.mpf("0.2")),
                         ("Mercury", mp.mpf("1476.6250382504018"), mp.mpf("2201.6727557685685"), mp.mpf("5.7909e10"), mp.mpf("0.205630")),
                         ("LAGEOS-II", mp.mpf("4.4350280e-3"), mp.mpf("2201.6727557685685"), mp.mpf("1.2163e7"), mp.mpf("0.0135"))):
    d0 = prec(GR, M, ell, a, e)
    p = a * (1 - e * e)
    out[nm] = {"GR/(6 pi M/p)": float(d0 / (6 * mp.pi * M / p)), "GH rel": float((prec(GH, M, ell, a, e) - d0) / d0),
               "GC rel": float((prec(GC, M, ell, a, e) - d0) / d0), "formula": float(-(4 + e * e) * ell ** 2 / p ** 2)}
print(json.dumps(out, indent=1))
open(__file__.replace(".py", ".json"), "w").write(json.dumps(out, indent=1))
