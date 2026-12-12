#!/usr/bin/env python3
"""Verifier, B1 + B2.  Route different from the checker (who used closed sympy formulas):
 (1) Mukhanov-Sasaki equation for a fluid p = w rho at finite small k, integrated numerically in conformal time
     in a contracting GR background a = (-tau)^alpha, alpha = 2/(1+3w):  zeta'' + (2 alpha/tau) zeta' + w k^2 zeta = 0.
     Measured: local slope d ln|tau zeta'| / d ln|H| (the non-constant mode), and the drift of the constant mode.
 (2) Bianchi I + fluid integrated numerically (H^2 = rho + sigma^2, units 8 pi G/3 = 1): slope d ln Omega_sigma / d ln|H|.
 (3) Table B2 by direct integration of the GR contraction from H_0 to H_b = c/l in e-folds (no closed formula):
     d ln rho/dN = -3(1+w), d ln sigma^2/dN = -6, d ln(zeta_N)/dN from d(a^3 eps H zeta_N)/dN = 0 (k -> 0).
No fitting.  Constants: c exact, Mpc = 3.0856775814913673e22 m.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

out = {}
WS = [("0", 0.0), ("1/3", 1.0 / 3.0), ("1", 1.0), ("10", 10.0), ("50", 50.0)]

# ---------- (1) MS at finite k
ms = []
for name, w in WS:
    alpha = 2.0 / (1.0 + 3.0 * w)
    k = 1e-3
    # variables in s = ln(-tau): tau from -1 to -1e-9 (contraction towards tau -> 0-)
    def rhs(s, y, alpha=alpha, w=w, k=k):
        z, lp = y           # lp = ln(tau zeta') ; tau zeta' = d zeta/d s stays positive for the superhorizon second mode
        tau2 = math.exp(2 * s)
        p = math.exp(lp)
        # zeta_ss + (2 alpha - 1) zeta_s + w k^2 tau^2 zeta = 0
        return [p, (1 - 2 * alpha) - w * k * k * tau2 * z / p]
    sol = solve_ivp(rhs, [0.0, math.log(1e-9)], [0.0, 0.0], rtol=1e-12, atol=1e-12, dense_output=True, method="DOP853")
    s1, s2 = math.log(1e-4), math.log(1e-8)
    lp1, lp2 = sol.sol(s1)[1], sol.sol(s2)[1]
    # ln|H| = -(1+alpha) s + const
    slope = (lp2 - lp1) / (-(1 + alpha) * (s2 - s1))
    # constant mode: start with zeta = 1, zeta_s = 0 (linear variables)
    def rhs2(s, y, alpha=alpha, w=w, k=k):
        z, p = y
        return [p, (1 - 2 * alpha) * p - w * k * k * math.exp(2 * s) * z]
    sol2 = solve_ivp(rhs2, [0.0, math.log(1e-9)], [1.0, 0.0], rtol=1e-12, atol=1e-18, method="DOP853")
    ms.append({"w": name, "measured d ln|tau dzeta_dtau|/d ln|H| (second mode)": float(slope), "claim (1-w)/(1+w)": (1 - w) / (1 + w),
               "diff": float(slope - (1 - w) / (1 + w)),
               "start zeta=1, dzeta=0 at k|tau|=1e-3: zeta(end)/zeta(start)": float(sol2.y[0, -1]),
               "note": "w = 1: tau zeta' = const, i.e. zeta ~ ln|tau| (logarithmic), exponent 0" if w == 1.0 else ""})
out["MS_finite_k"] = ms
out["MS_note"] = "For w < 1 (w != 0) the k^2 term feeds the non-constant mode at order w k^2 tau^2; it then grows and overtakes the constant one (w = 1/3: -110 after 9 decades in tau). For w >= 1 the constant mode survives unchanged to 1e-5: it is NOT suppressed by w > 1."

# ---------- (2) Bianchi I + fluid
bi = []
for name, w in WS:
    def rhs(N, y, w=w):          # y = [ln rho, ln sig2]; N = ln a decreasing
        return [-3 * (1 + w), -6.0]
    r0, s0 = 0.0, math.log(1e-30)
    Ns = np.linspace(0, -3.0, 7)
    sol = solve_ivp(rhs, [0, -3.0], [r0, s0], t_eval=Ns, rtol=1e-12, atol=1e-14)
    rho, sig2 = np.exp(sol.y[0]), np.exp(sol.y[1])
    H2 = rho + sig2
    Om = sig2 / H2
    slope = (math.log(Om[-1]) - math.log(Om[0])) / (0.5 * (math.log(H2[-1]) - math.log(H2[0])))
    bi.append({"w": name, "measured d ln Omega_sigma/d ln|H|": slope, "claim 2(1-w)/(1+w)": 2 * (1 - w) / (1 + w), "diff": slope - 2 * (1 - w) / (1 + w)})
out["BianchiI"] = bi

# ---------- (3) table
c = 299792458.0; Mpc = 3.0856775814913673e22
ratios = {}
for l in (2200.0, 2201.7):
    for H0 in (67.4, 70.0):
        ratios[f"l={l} m, H0={H0}"] = math.log10((c / l) / (H0 * 1e3 / Mpc))
out["log10(H_b/H_0)"] = ratios
L = ratios["l=2200.0 m, H0=67.4"] * math.log(10)          # ln(H_b/H_0)
claim = {"0": (22.8, 45.6, 35.0), "1/3": (11.4, 22.8, 26.2), "1": (0.0, 0.0, 17.5), "10": (-18.7, -37.3, 3.18), "50": (-21.9, -43.8, 0.69)}
tab = []; allok = True
for name, w in WS:
    # integrate in N until ln H reaches L: event
    def rhs(N, y, w=w):
        lnrho, lnsig2, lnzN = y
        dlnH = -1.5 * (1 + w)
        return [-3 * (1 + w), -6.0, -3.0 - dlnH]       # zeta_N ~ 1/(a^3 H)
    def ev(N, y): return 0.5 * y[0] - L
    ev.terminal = True
    sol = solve_ivp(rhs, [0, -200.0], [0.0, 0.0, 0.0], events=ev, rtol=1e-12, atol=1e-12)
    Nend = sol.t_events[0][0]; yend = sol.y_events[0][0]
    logR = yend[2] / math.log(10)                      # second mode amplitude ~ zeta_N for a power law
    logOm = (yend[1] - yend[0]) / math.log(10)
    Na = -Nend
    cl = claim[name]
    tol_n = 0.01 if name in ("10", "50") else 0.06
    ok = abs(logR - cl[0]) < 0.06 and abs(logOm - cl[1]) < 0.06 and abs(Na - cl[2]) < tol_n
    allok &= ok
    tab.append({"w": name, "log10 R factor (num)": logR, "log10 Omega_sigma factor (num)": logOm, "N_a (num)": Na, "claimed": cl, "ok": bool(ok)})
out["table_B2"] = tab; out["all_cells_ok"] = bool(allok)
# Newtonian-gauge potential second mode Phi ~ H/a as a power of |H| (analytic one-liner, for the qualifier)
out["Phi_mode_H_over_a_power_of_|H|"] = {name: 1 + 2 / (3 * (1 + w)) for name, w in WS}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
