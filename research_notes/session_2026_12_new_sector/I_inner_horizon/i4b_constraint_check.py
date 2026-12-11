#!/usr/bin/env python3
"""I step 3a (check): integrated uu-constraint and mass consistency on the last row of the two-flux dust run (3 Msun, eta_in = 1e-2, A = 2e-2).
lam(u) must equal lam(0) - Int_0^u e^{-2s} Eu eps^2 / r du  (constraint lam_u + e^{-2s} r T_uu eps^2 = 0, not imposed by the scheme),
and M from psi must equal M integrated along v with the mass equation.  The first cells next to u = 0 carry no physical outgoing flux
(Eu ~ u^3) and are dominated by the truncation error (fake outgoing flux ~ 3e-6 (h/0.01)^2); they are reported separately."""
import json
from pathlib import Path
import numpy as np
from i_lib import *

P = 12; M0 = 3 * MSUN; rm, rp = horizons(M0); km, kp = kappas(M0); v_i = 1 / kp; r0 = rm + 0.9; U = 1.3
res = []
for kv_end in (10.0, 25.0, 38.0, 44.0):
    for Nu, dv in ((1300, 0.01), (2600, 0.005)):
        Nv = int(round(kv_end / km / dv)); L0 = (P - 1) * 1e-2 * M0 / v_i
        Ev = lambda v: L0 * smoothstep(v, v_i, v_i + 1.0)[0] * (np.asarray(v, float) / v_i) ** (-P)
        Eu = lambda u: 2e-2 * smoothstep(u, 0.0, 0.2)[0]
        idata = initial_data(M0, r0, Nu, Nv, U / Nu, dv, Eu=Eu, Ev=Ev, v0=v_i)
        out = evolve(idata, [Nu // 2])
        f = out["final"]; r, s, lam, b = f[0], f[1], f[3], f[4]; un = idata["un"]; du = idata["du"]
        psi = (1 + 4 * lam * b) / r ** 2; eps = 1 - psi
        src = np.exp(-2 * s) * idata["Eu_n"] / r * eps ** 2
        pred = lam[0] - np.concatenate([[0], np.cumsum(0.5 * (src[1:] + src[:-1]) * du)])
        rel = np.abs(lam - pred) / np.abs(lam)
        sel = un > 0.05
        res.append({"kappa_minus (v - v_i)": kv_end, "Nu": Nu, "dv": dv, "median rel. error of the integrated uu-constraint": float(np.median(rel)),
                    "max rel. error for u > 0.05": float(rel[sel].max()), "max rel. error for u <= 0.05 (fake-flux zone)": float(rel[~sel].max()),
                    "max |M_psi/M_integrated - 1| for u > 0.05": float(np.max(np.abs(mass_from_psi(r, psi) / f[9] - 1)[sel])),
                    "max |s_u| du (resolution of the front in u)": float(np.abs(f[7]).max() * du)})
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res[-1].items()})
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
