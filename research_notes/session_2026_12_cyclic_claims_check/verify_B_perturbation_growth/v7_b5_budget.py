#!/usr/bin/env python3
"""Verifier, B5.  Route different from the checker's closed formulas: the closed-universe bounce of the task K/H background
   l^2 H^2 = x/(1+x) - l^2/R^2,   x = x_0 (R_0/R)^(3(1+w))
is located by root finding in ln R for a universe that starts contracting TODAY (H_0, curvature radius R_K0) with one fluid w.
Outputs: contraction e-folds to the bounce, density at the bounce vs Planck, e-folds spent in the GR phase (x < 1).
Also the fixed-density alternative (bounce when x = 1): N_a, N_exp from entropy conservation, Delta N, e^(-3 Delta N)."""
import json, math
from pathlib import Path
from scipy.optimize import brentq

c = 299792458.0; G = 6.67430e-11; hbar = 1.054571817e-34; kB = 1.380649e-23; Mpc = 3.0856775814913673e22
l = 2201.7; H0 = 67.4e3 / Mpc; T0 = 2.7255; gs0 = 3.909
lP = math.sqrt(hbar * G / c ** 3)
out = {"log10(rho_Planck/rho_c) = log10[(8 pi/3)(l/l_P)^2]": math.log10(8 * math.pi / 3 * (l / lP) ** 2)}
x0 = (H0 * l / c) ** 2                      # total density today in units of rho_c (curvature term neglected at the 1e-2 level)
out["x_0 = (H_0 l/c)^2"] = x0
rows = []
for OK in (-0.0005, -0.002, -0.01):
    R0 = c / (H0 * math.sqrt(-OK))
    for wn, w in (("1/3", 1 / 3), ("10", 10.0), ("50", 50.0)):
        def lnx(lnR): return math.log(x0) + 3 * (1 + w) * (math.log(R0) - lnR)
        def f(lnR):
            lx = lnx(lnR)
            ln_s = lx - (math.log1p(math.exp(lx)) if lx < 700 else lx)     # ln[x/(1+x)]
            return ln_s - 2 * (math.log(l) - lnR)
        lnRb = brentq(f, math.log(l) - 1.0, math.log(R0) - 1e-6, xtol=1e-14)
        lnR1 = math.log(R0) - (-math.log(x0)) / (3 * (1 + w))               # x = 1
        rows.append({"Omega_K": OK, "w": wn, "R_bounce/l": math.exp(lnRb - math.log(l)),
                     "contraction e-folds to the closed bounce": math.log(R0) - lnRb,
                     "of which GR phase (x<1)": math.log(R0) - lnR1, "of which saturated phase (x>1)": lnR1 - lnRb,
                     "log10 x_b": lnx(lnRb) / math.log(10),
                     "above Planck density": bool(lnx(lnRb) / math.log(10) > out["log10(rho_Planck/rho_c) = log10[(8 pi/3)(l/l_P)^2]"]),
                     "(l/R)^2 when x = 1": math.exp(2 * (math.log(l) - lnR1))})
out["closed_bounce_starting_today_single_fluid"] = rows
out["note_w=1/3"] = "w = 1/3 from today is not the real universe (matter era ignored); it is listed only as a scale: x_b comes out near the task H range"
# fixed-density alternative: bounce when H = c/l (x ~ 1), radiation after, expansion back to today's temperature
alt = []
for Tb_MeV, gsb in ((289.6, 61.75), (309.2, 61.75)):
    Nexp = math.log(Tb_MeV * 1e6 * 1.602176634e-19 / (kB * T0) * (gsb / gs0) ** (1 / 3))
    for wn, w in (("10", 10.0), ("50", 50.0)):
        Na = 2 * math.log((c / l) / H0) / (3 * (1 + w))
        alt.append({"T_b_MeV": Tb_MeV, "g_s(T_b) assumed": gsb, "N_exp": Nexp, "w": wn, "N_a": Na, "Delta N": Nexp - Na,
                    "log10 e^(-3 Delta N)": -3 * (Nexp - Na) / math.log(10)})
out["fixed_density_bounce_alternative"] = alt
out["note_alt"] = "T_b = 289.6 / 309.2 MeV is the temperature at rho_c quoted in H_closed_bounce/REPORT_RU.md:98; g_s = 61.75 at that temperature is my assumption (from memory: quarks u,d,s + gluons + leptons e,mu + photons + neutrinos)."
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
