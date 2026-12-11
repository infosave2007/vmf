#!/usr/bin/env python3
"""I step 1a: code tests.  (i) static GH vacuum is reproduced (M constant, psi = psi_static(r)), second-order convergence;
(ii) basic numbers r_pm, kappa_pm in units of ell and km."""
import json
from pathlib import Path
import numpy as np
from i_lib import *

res = {"numbers": []}
for ms in (3.0, 10.0, 62.0, 1e6):
    M = ms * MSUN
    rm, rp = horizons(M)
    km, kp = kappas(M)
    res["numbers"].append({"M_sun": ms, "M/ell": M, "r_plus_km": rp * ELL_KM, "r_minus_km": rm * ELL_KM, "r_minus/ell": rm,
                           "kappa_minus*ell": km, "kappa_plus*ell": kp, "kappa_minus/kappa_plus": km / kp,
                           "u(r_minus)": 2 * M / rm ** 3, "f*(r_minus) = 1 - r_minus^2/ell^2": 1 - rm ** 2,
                           "e-fold of blueshift 1/kappa_minus (us)": ELL_KM / km / 299792.458 * 1e6})
print(json.dumps(res["numbers"], indent=1))

M = 3 * MSUN
rm, rp = horizons(M)
r0 = rm + 0.75 * (rp - rm)
r1 = rm + 0.10 * (rp - rm)
U, V = 2 * (r0 - r1), 30.0
conv = []
prev = None
for k, N in enumerate((200, 400, 800)):
    Nu, Nv = N, 6 * N
    idata = initial_data(M, r0, Nu, Nv, U / Nu, V / Nv)
    out = evolve(idata, [Nu // 2, Nu])
    fin = out["final"]
    r, s, a, b = fin[0], fin[1], fin[3], fin[4]
    psi = (1 + 4 * a * b) / r ** 2      # a here is lam = e^{-2s} r_u
    errpsi = np.max(np.abs(psi - psi0(r, M)))
    errM = np.max(np.abs(fin[9] / M - 1))
    Mpsi = mass_from_psi(r, psi)
    rows = out["rows"]
    conv.append({"Nu": Nu, "Nv": Nv, "rc": out["rc"], "max|psi - psi_static(r)| on last row": float(errpsi), "max|M_psi/M - 1| last row": float(np.max(np.abs(Mpsi / M - 1))),
                 "max|M_int/M - 1|": float(errM), "max Cuu": float(rows[:, 8].max()), "max Cvv": float(rows[:, 9].max()), "max K": float(rows[:, 0].max()),
                 "r(last u, last v) - r_minus": float(r[-1] - rm), "r_mid": float(r[Nu // 2])})
    print(conv[-1])
res["static_test_3Msun"] = conv
res["static_convergence_order (psi error)"] = [float(np.log2(conv[i]["max|psi - psi_static(r)| on last row"] / conv[i + 1]["max|psi - psi_static(r)| on last row"])) for i in range(2)]
print(res["static_convergence_order (psi error)"])
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
