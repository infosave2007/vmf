#!/usr/bin/env python3
"""V6: generalised DTR against own evolution of two thick crossing null-dust shells (3 Msun), widths -> 0. Own code (v2_lib)."""
import numpy as np, json
from scipy.optimize import brentq
from v2_lib import *
M0 = 3 * MSUN; rm, rp = horizons(M0)
def bump(x, x1, x2):
    t = (np.asarray(x, float) - x1) / (x2 - x1)
    return np.where((t > 0) & (t < 1), np.sin(np.pi * np.clip(t, 0, 1)) ** 4, 0.0)
def W(M, r):
    q = 1 - r * r
    return M / q - r ** 5 / (2 * q * q) * np.log(abs(r ** 3 + 2 * q * M))
fgh = lambda M, r: 1 - 2 * M * r * r / (r ** 3 + 2 * M)
res = []
for dr0, Ein, Aout in ((0.05, 0.30, 6.0), (0.30, 0.30, 1.0)):
    for w in (0.08, 0.04, 0.02, 0.01):
        U = V = 0.10 + w + 0.06
        N = int(round(3200 * U / 0.2))
        r0 = rm + dr0 + (0.10 + w / 2) / 2
        Ev = lambda v, w=w: Ein * bump(v, 0.10, 0.10 + w) / (3 * w / 8)
        Eu = lambda u, w=w: Aout * bump(u, 0.10, 0.10 + w) / (3 * w / 8)
        un = np.linspace(0, U, N + 1)
        ic = int(round((0.10 + w / 2) / (U / N)))
        o = run(M0, r0, un, 0.0, N, V / N, Eu, Ev, lines_u=(0.0, un[ic], U), want_rows=False)
        L0, Lc, L1 = o["lines"][0], o["lines"][ic], o["lines"][N]
        MA, MB, MC, MD = L0["M"][0], L0["M"][-1], L1["M"][0], L1["M"][-1]
        rc = Lc["r"][ic]
        target = W(MC, rc) + W(MB, rc) - W(MA, rc)
        hi = max(MB, MC) + 1.0
        while W(hi, rc) - target > 0: hi *= 2
        MDg = brentq(lambda m: W(m, rc) - target, MC, hi, xtol=1e-14)
        fD = fgh(MB, rc) * fgh(MC, rc) / fgh(MA, rc); q = 1 - rc * rc
        MDk = rc ** 3 * (1 - fD) / (2 * (fD - q)) if fD > q else None
        s_jump = 0.5 * ((L1["al"][-1] - L1["nu"][-1]) - (L0["al"][-1] - L0["nu"][-1]) - ((L1["al"][0] - L1["nu"][0]) - (L0["al"][0] - L0["nu"][0])))
        res.append(dict(dr0=dr0, w=w, rc_minus_rm=float(rc - rm), MA=float(MA), MB=float(MB), MC=float(MC), MD_num=float(MD), MD_gdtr=float(MDg), rel_gdtr=float(MDg / MD - 1),
                        rel_classical=(float(MDk / MD - 1) if MDk else None), s_jump=float(s_jump)))
        print(res[-1], flush=True)
json.dump(res, open("v6_gdtr_thick.json", "w"), indent=1)
