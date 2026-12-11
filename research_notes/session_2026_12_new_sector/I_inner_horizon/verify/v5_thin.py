#!/usr/bin/env python3
"""V5: thin-shell spot checks with own code. (a) gDTR table by direct quadrature of dM/f (mpmath), (b) Ori-type ODE dM2/f2 = dM1/f1."""
import mpmath as mp, numpy as np, json
from scipy.integrate import solve_ivp
from v2_lib import MSUN, horizons, kappas
mp.mp.dps = 60
out = {"gdtr": [], "ori": []}
P = 12
for ms in (3.0, 10.0, 62.0, 1e6):
    km, kp = kappas(ms * MSUN)
    for kv in (40, 160, 1000, 10000):
        mp.mp.dps = 80 + int(kv / 2.3)
        M = mp.mpf(ms) * mp.mpf(MSUN)
        f = lambda m, r: 1 - 2 * m * r ** 2 / (r ** 3 + 2 * m)
        rm = mp.findroot(lambda r: r ** 3 - 2 * M * r ** 2 + 2 * M, horizons(ms * MSUN)[0])
        dfdr = mp.diff(lambda r: f(M, r), rm)
        fA = -mp.mpf("0.1") * mp.e ** (-kv)
        r0 = rm + fA / dfdr
        for _ in range(3):                        # Newton polish of f(M, r0) = fA
            r0 = r0 - (f(M, r0) - fA) / mp.diff(lambda r: f(M, r), r0)
        MB = M + mp.mpf("1e-2") * M * (1 + mp.mpf(kp) * kv / km) ** (-P)
        MC = M + mp.mpf("1e-2") * M
        q = 1 - r0 ** 2
        W = lambda m: m / q - r0 ** 5 / (2 * q ** 2) * mp.log(abs(r0 ** 3 + 2 * q * m))   # own antiderivative of 1/f at fixed r
        chk = None
        if kv == 40:
            lhs_quad = mp.quad(lambda x: 1 / f(M + x, r0), mp.linspace(0, MB - M, 3))
            chk = float(abs(lhs_quad / (W(MB) - W(M)) - 1))
        target = W(MC) + W(MB) - W(M)
        g = lambda m: W(m) - target
        lo, hi = MC, MC + 1
        while g(hi) > 0:
            hi = MC + 2 * (hi - MC)
        for _ in range(200):
            mid = (lo + hi) / 2
            if g(mid) > 0: lo = mid
            else: hi = mid
        MD = (lo + hi) / 2
        uD = 2 * MD / r0 ** 3
        K = 12 * uD ** 2 * (2 * uD ** 4 - 2 * uD ** 3 + 18 * uD ** 2 - 4 * uD + 1) / (uD + 1) ** 6
        out["gdtr"].append(dict(M_sun=ms, kv=kv, MD_over_M=float(MD / M), K_D=float(K), quad_check=chk))
        print(ms, kv, "M_D/M %.5g  K_D %.5g  quadrature check %s" % (float(MD / M), float(K), chk), flush=True)
# Ori
for ms, eta_out in ((3.0, 1e-2), (3.0, 1e-8), (10.0, 1e-2), (62.0, 1e-2)):
    mf = ms * MSUN; rm, rp = horizons(mf); km, kp = kappas(mf); v0 = 1 / kp; d0 = 1e-2 * mf
    M1 = lambda v: mf - d0 * (v / v0) ** (-(P - 1)); dM1 = lambda v: (P - 1) * d0 / v0 * (v / v0) ** (-P)
    fR = lambda m, R: R * (2 * m / (R ** 3 + 2 * m)) * (1 - 3 * (2 * m / (R ** 3 + 2 * m)))
    fM = lambda m, R: -2 * R ** 5 / (R ** 3 + 2 * m) ** 2
    rm0, rp0 = horizons(M1(v0)); R0 = rm0 + 0.5 * (rp0 - rm0) if rp0 - rm0 < 1.0 else rm0 + 0.5
    def rhs(v, y):
        R, f1, lnD = y; D = np.exp(lnD); m1 = M1(v)
        return [f1 / 2, fR(m1, R) * f1 / 2 + fM(m1, R) * dM1(v), -2 * R ** 5 * dM1(v) / ((R ** 3 + 2 * m1) * (R ** 3 + 2 * m1 + 2 * D) * f1)]
    f10 = 1 - 2 * M1(v0) * R0 ** 2 / (R0 ** 3 + 2 * M1(v0))
    kvg = np.linspace(0, 3000, 30001)
    s = solve_ivp(rhs, (v0, v0 + 3000 / km), [R0, f10, np.log(eta_out * mf)], t_eval=v0 + kvg / km, method="LSODA", rtol=1e-11, atol=1e-14)
    R, f1, lnD = s.y; D = np.exp(lnD); M2 = M1(s.t) + D
    slope = np.polyfit(s.t[kvg >= 900], M2[kvg >= 900], 1)[0]
    sat = float(np.interp(1.0, 2 * D / R ** 3, kvg))
    u2 = 2 * M2 / R ** 3
    K = 12 * u2 ** 2 * (2 * u2 ** 4 - 2 * u2 ** 3 + 18 * u2 ** 2 - 4 * u2 + 1) / (u2 + 1) ** 6
    print("Ori", ms, eta_out, "late slope dM2/dv %.4f  formula %.4f  saturation kv %.1f  max K2 %.4f" % (slope, km * rm ** 5 / (2 * abs(1 - rm ** 2)), sat, K.max()))
    out["ori"].append(dict(M_sun=ms, eta_out=eta_out, slope=float(slope), formula=float(km * rm ** 5 / (2 * abs(1 - rm ** 2))), sat_kv=sat, maxK=float(K.max())))
json.dump(out, open("v5_thin.json", "w"), indent=1)
