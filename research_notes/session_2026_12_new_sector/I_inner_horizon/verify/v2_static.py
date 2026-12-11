#!/usr/bin/env python3
"""V2a: static GH test of the verifier code (no fluxes): r(u, v) must satisfy f(r, M0) = 2 N b with M constant; compare with exact tortoise relation."""
import numpy as np, json
from v2_lib import *
from scipy.integrate import quad
M0 = 3 * MSUN
rm, rp = horizons(M0); km, kp = kappas(M0)
print("3 Msun: r-/ell %.6f r+/ell %.6f kappa-/kappa+ %.4f kappa- ell %.5f" % (rm, rp, km / kp, km))
for ms in (3, 10, 62, 1e6):
    M = ms * MSUN; a, c = horizons(M); k1, k2 = kappas(M)
    print(ms, "r-/ell %.7f  kappa-/kappa+ %.5g  kappa- ell %.5f" % (a, k1 / k2, k1))
zero = lambda x: np.zeros_like(np.asarray(x, float))
out = {}
for Nu, dv in ((325, 0.04), (650, 0.02), (1300, 0.01)):
    v0 = 1 / kp
    Nv = int(round(20 / km / dv))
    o = run(M0, rm + 0.9, np.linspace(0, 1.3, Nu + 1), v0, Nv, dv, zero, zero, lines_u=(0.65, 1.3))
    errs = []
    for i, L in o["lines"].items():
        u = o["un"][i]
        # exact: static solution in these coordinates. On v = v0: r = r0 - u/2. Along u = const: dr/dv = f/(2N), N = 1 on u=0 and N const along u in vacuum... N(u,v0)=1 and nu_u = 0 -> N = 1 everywhere.
        # so r(u, v) solves dr/dv = f(r)/2 from r(u, v0) = r0 - u/2
        s = solve_ivp(lambda v, y: [fstat(y[0], M0) / 2], (o["vn"][0], o["vn"][-1]), [rm + 0.9 - u / 2], t_eval=o["vn"], rtol=1e-13, atol=1e-15, method="DOP853")
        e_r = np.max(np.abs(L["r"] - s.y[0]))
        e_M = np.max(np.abs(L["M"] / M0 - 1))
        Kex = lambda uu: 12 * uu ** 2 * (2 * uu ** 4 - 2 * uu ** 3 + 18 * uu ** 2 - 4 * uu + 1) / (1 + uu) ** 6
        e_K = np.max(np.abs(L["K"] - Kex(2 * M0 / L["r"] ** 3)))
        errs.append((float(u), float(e_r), float(e_M), float(e_K)))
    print(Nu, dv, errs, "maxit %.1e" % o["maxit"], "max Cv %.2e" % o["maxCv"].max())
    out[str(Nu)] = errs
e = [out[k][1][1] for k in ("325", "650", "1300")]
print("order in r at u = 1.3:", np.log2(e[0] / e[1]), np.log2(e[1] / e[2]))
