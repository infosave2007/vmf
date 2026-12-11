#!/usr/bin/env python3
"""Task J (c), SURROGATE declared in advance (does not enter the decision).

The axial quadratic action of the 4D theories does not exist on the Hayward exterior (j3).  As a scale estimate only,
axial perturbations of the Hayward metric are treated as GR plus an effective anisotropic fluid:
    V(r) = f [ l(l+1)/r^2 - 6 m(r)/r^3 + 2 m'(r)/r^2 ],   m(r) = M r^3/(r^3 + 2 M ell^2),   f = 1 - 2m/r,
and the fundamental l = 2 quasinormal mode is computed with the 3rd-order WKB formula (Iyer-Will 1987).
M = 10 Msun, ell = 2.2017 km.  Schwarzschild is computed with the same code (known value M w = 0.37367 - 0.08896 i)."""
from __future__ import annotations

import json

import mpmath as mp
import sympy as sp

mp.mp.dps = 40
ELL_KM = mp.mpf("2.2017")
GMSUN_KM = mp.mpf("1.476625")
C_KM_S = mp.mpf("299792.458")


def wkb3(Vexpr, fexpr, r, l, n=0, r_guess=None):
    """3rd-order WKB.  Vexpr, fexpr sympy expressions in r; derivatives with respect to r_* (d/dr_* = f d/dr)."""
    D = lambda e: fexpr * sp.diff(e, r)   # no simplify: Float coefficients make it very slow
    ders = [Vexpr]
    for _ in range(6):
        ders.append(D(ders[-1]))
    fn = [sp.lambdify(r, e, "mpmath") for e in ders]
    r0 = mp.findroot(fn[1], r_guess)
    V0, _, V2, V3, V4, V5, V6 = [g(r0) for g in fn]
    al = mp.mpf(n) + mp.mpf(1) / 2
    s = mp.sqrt(-2 * V2)
    Lam = (1 / s) * (mp.mpf(1) / 8 * (V4 / V2) * (mp.mpf(1) / 4 + al ** 2) - mp.mpf(1) / 288 * (V3 / V2) ** 2 * (7 + 60 * al ** 2))
    Om = (1 / (-2 * V2)) * (mp.mpf(5) / 6912 * (V3 / V2) ** 4 * (77 + 188 * al ** 2)
                            - mp.mpf(1) / 384 * (V3 ** 2 * V4 / V2 ** 3) * (51 + 100 * al ** 2)
                            + mp.mpf(1) / 2304 * (V4 / V2) ** 2 * (67 + 68 * al ** 2)
                            + mp.mpf(1) / 288 * (V3 * V5 / V2 ** 2) * (19 + 28 * al ** 2)
                            - mp.mpf(1) / 288 * (V6 / V2) * (5 + 4 * al ** 2))
    w2 = (V0 + s * Lam) - 1j * al * s * (1 + Om)
    w = mp.sqrt(w2)
    if w.real < 0:
        w = -w
    return w, r0, V0


r = sp.Symbol("r", positive=True)
out = {"script": "j5_qnm_surrogate.py", "status": "SURROGATE (GR + effective anisotropic fluid); NOT derived from the 4D action; does not enter the decision"}
rows = {}
for Msun in (10, 62, 3):
    M = Msun * GMSUN_KM / ELL_KM     # in units of ell
    Ms = sp.Float(str(M), 40)
    m = Ms * r ** 3 / (r ** 3 + 2 * Ms)
    fH = 1 - 2 * m / r
    l = 2
    VH = fH * (l * (l + 1) / r ** 2 - 6 * m / r ** 3 + 2 * sp.diff(m, r) / r ** 2)
    fS = 1 - 2 * Ms / r
    VS = fS * (l * (l + 1) / r ** 2 - 6 * Ms / r ** 3)
    wH, rH, VH0 = wkb3(VH, fH, r, l, 0, 3.3 * M)
    wS, rS, VS0 = wkb3(VS, fS, r, l, 0, 3.3 * M)
    hz = lambda w: w.real * C_KM_S / (2 * mp.pi * ELL_KM)   # w in 1/ell
    rows[str(Msun)] = {"M/ell": mp.nstr(M, 8), "u_at_peak = 2 M ell^2/r^3": mp.nstr(2 * M / rH ** 3, 5),
                       "Schwarzschild M*omega (WKB3)": mp.nstr(wS * M, 8), "Hayward M*omega (WKB3)": mp.nstr(wH * M, 8),
                       "Schwarzschild f_Hz": mp.nstr(hz(wS), 7), "Hayward f_Hz": mp.nstr(hz(wH), 7),
                       "rel_shift_Re": mp.nstr(wH.real / wS.real - 1, 5), "rel_shift_Im": mp.nstr(wH.imag / wS.imag - 1, 5),
                       "peak_r_over_M (Hayward, Schw)": [mp.nstr(rH / M, 8), mp.nstr(rS / M, 8)],
                       "damping_time_ms (Hayward, Schw)": [mp.nstr(-1 / (wH.imag) * ELL_KM / C_KM_S * 1000, 6), mp.nstr(-1 / (wS.imag) * ELL_KM / C_KM_S * 1000, 6)]}
    print(Msun, rows[str(Msun)], flush=True)
out["l=2_n=0"] = rows
out["known_exact_Schwarzschild"] = "M*omega = 0.37367 - 0.08896 i (Leaver); WKB3 error ~ 1e-3"
out["round3_light_ring_estimate_10Msun"] = {"Re": "+1.66e-3", "Im": "-3.3e-3"}
with open("j5_qnm_surrogate.json", "w") as fh:
    json.dump(out, fh, indent=1)
