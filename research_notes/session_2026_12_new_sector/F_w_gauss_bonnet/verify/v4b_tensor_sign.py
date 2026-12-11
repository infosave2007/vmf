#!/usr/bin/env python3
"""Sign of F_T = 1/kappa + 8 fddot and of c_T^2 = F_T/G_T ALONG the tracking branch up to rho_c (the builder quotes only the leading s^2 x^3 size).
Leading order (radiation): kappa*8*fddot = 2 s gddot = -160 s^2 x^3, kappa*8*H*fdot = 16 s^2 x^3 -> c_T^2 = 1 - 176 s^2 x^3."""
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import importlib.util
spec = importlib.util.spec_from_file_location("v4", Path(__file__).with_name("v4_cosmology.py"))
import io, contextlib
v4 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(v4)
res = {}
for sv in (0.5, 1.0, 2.0, 4.0):
    for nm, wfl in (("radiation", 1 / 3), ("dust", 0.0)):
        o, sol, n, xs = v4.track(sv, wfl, x_start=0.02, x_end=60.0)
        def FTGT(xt, hN=2e-4):
            Nn0 = -math.log(xt / xs) / n
            def fdot(Nn):
                Hh, g = sol.sol(Nn)
                x = xs * math.exp(-n * Nn)
                gp = (x + g * g - Hh * Hh) / (2 * sv * Hh ** 4)
                return (sv / 12) * Hh * gp, Hh
            fd, Hh = fdot(Nn0)
            fdd = Hh * (fdot(Nn0 + hN)[0] - fdot(Nn0 - hN)[0]) / (2 * hN)
            return 1 + 24 * fdd, 1 + 24 * Hh * fd          # kappa F_T, kappa G_T (kappa = 3)
        xsamp = np.geomspace(0.03, 50, 400)
        FT = np.array([FTGT(x)[0] for x in xsamp]); GT = np.array([FTGT(x)[1] for x in xsamp])
        row = {"kappa F_T at x=0.05,0.2,0.5,1,5": [float(FTGT(x)[0]) for x in (0.05, 0.2, 0.5, 1, 5)],
               "kappa G_T at x=0.05,0.2,0.5,1,5": [float(FTGT(x)[1]) for x in (0.05, 0.2, 0.5, 1, 5)],
               "min kappa G_T": float(GT.min()), "min kappa F_T": float(FT.min())}
        neg = np.where(FT < 0)[0]
        if len(neg):
            i = neg[0]
            row["x where F_T first changes sign"] = float(brentq(lambda x: FTGT(x)[0], xsamp[i - 1], xsamp[i]))
            row["x range with F_T < 0 (sampled)"] = [float(xsamp[neg[0]]), float(xsamp[neg[-1]])]
        else:
            row["x where F_T first changes sign"] = None
        if wfl > 0 and sv == 1.0:
            row["(1-c_T^2)/x^3 at x=0.03 (expect 176 s^2)"] = float((1 - FTGT(0.03)[0] / FTGT(0.03)[1]) / 0.03 ** 3)
        res[f"s={sv} {nm}"] = row
        print(f"s={sv} {nm}", row)
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
