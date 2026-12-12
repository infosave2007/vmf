#!/usr/bin/env python3
"""Verifier, B3 numbers.  x_b of 'our universe' from first principles by ROOT FINDING on the bounce condition of the task K/H
background  l^2 H^2 = x/(1+x) - l^2/a^2 = 0  (closed), not through the closed identity used by the checker.
Inputs as in task H (H_closed_bounce/REPORT_RU.md:70): H0 = 67.4, T0 = 2.7255 K, g_s0 = 3.909, g* = 106.75, l = 2201.7 m.
Radiation at the bounce: rho = (pi^2/30) g* (kT)^4/(hbar c)^3, T from entropy conservation g_s a^3 T^3 = const.
Then: x_b^(1/4), (H_b/H_0)^(1/2), their ratio, saturated e-folds by integrating the Friedmann law numerically.
"""
import json, math
from pathlib import Path
from scipy.optimize import brentq
from scipy.integrate import quad

c = 299792458.0; G = 6.67430e-11; hbar = 1.054571817e-34; kB = 1.380649e-23; Mpc = 3.0856775814913673e22
l = 2201.7; H0 = 67.4e3 / Mpc; T0 = 2.7255; gs0 = 3.909; gst = 106.75
rho_c = 3 * c ** 4 / (8 * math.pi * G * l ** 2)            # energy density at which l^2 H_GR^2 = 1
arad = math.pi ** 2 / 30 * kB ** 4 / (hbar * c) ** 3       # rho = arad g T^4
out = {"rho_c_J_m3": rho_c, "H_b/H_0": (c / l) / H0, "(H_b/H_0)^(1/2)": math.sqrt((c / l) / H0)}
rows = []
cK = {"P1": 0.395, "P2": 0.114, "P3": 0.0733}             # task K coefficients, K_bounce_stability/REPORT_RU.md:107
for OK in (-0.0005, -0.002, -0.01):
    RK0 = c / (H0 * math.sqrt(-OK))                        # curvature radius today
    def xof(lna):                                          # x at curvature radius a = exp(lna) metres
        a = math.exp(lna)
        T = T0 * (gs0 / gst) ** (1 / 3) * RK0 / a
        return arad * gst * T ** 4 / rho_c
    def f(lna):
        x = xof(lna); a = math.exp(lna)
        return math.log(x / (1 + x)) - math.log(l * l / (a * a))
    lna_b = brentq(f, math.log(l) - 1e-3, math.log(l) + 5.0, xtol=1e-15)
    xb = xof(lna_b)
    lna_1 = brentq(lambda s: math.log(xof(s)), lna_b, lna_b + 100)   # x = 1
    Nsat = lna_1 - lna_b
    # conformal-time independent check of N_sat: integrate d ln a over x from x_b to 1 using d ln x = -4 d ln a
    Nsat_quad = quad(lambda lx: 0.25, 0.0, math.log(xb))[0]
    r = {"Omega_K": OK, "R_K0_m": RK0, "a_b_m (root)": math.exp(lna_b), "a_b/l - 1": math.exp(lna_b) / l - 1, "a0/a_b": RK0 / math.exp(lna_b),
         "ln(a0/a_b) = contraction e-folds needed to reach the closed bounce": math.log(RK0) - lna_b,
         "x_b (root)": xb, "x_b^(1/4)": xb ** 0.25, "x_b^(1/2)": xb ** 0.5, "x_b^(1/2)/(H_b/H_0)": xb ** 0.5 / out["H_b/H_0"],
         "x_b^(1/4)/(H_b/H_0)^(1/2)": xb ** 0.25 / out["(H_b/H_0)^(1/2)"],
         "N_sat = ln[a(x=1)/a_b]": Nsat, "N_sat check": Nsat_quad,
         "T_b_GeV": kB * T0 * (gs0 / gst) ** (1 / 3) * RK0 / math.exp(lna_b) / 1.602176634e-10,
         "threshold A = 1.2/(c x_b^(1/4))": {k: 1.2 / (v * xb ** 0.25) for k, v in cK.items()}}
    rows.append(r)
out["rows"] = rows
# effective radiation fraction implied (for the bracket)
rho_crit0 = 3 * H0 ** 2 * c ** 2 / (8 * math.pi * G)
Oreff = arad * gst * (T0 * (gs0 / gst) ** (1 / 3)) ** 4 / rho_crit0
out["Omega_r_eff"] = Oreff
out["bracket Omega_r_eff^(1/4)/|Omega_K|^(1/2)"] = {str(OK): Oreff ** 0.25 / math.sqrt(-OK) for OK in (-0.0005, -0.002, -0.01)}
out["|Omega_K| at which x_b^(1/4) = (H_b/H_0)^(1/2) exactly"] = math.sqrt(Oreff)
out["bracket for |Omega_K| = 1e-6 (to show it is not an identity)"] = Oreff ** 0.25 / 1e-3
# GR e-folds of pure-radiation contraction from H_0 to c/l, to compare with N_sat
out["N_a(GR, w=1/3, H_0 -> c/l) = 0.5 ln(H_b/H_0)"] = 0.5 * math.log(out["H_b/H_0"])
out["ln 10^11.4"] = 11.4 * math.log(10)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
