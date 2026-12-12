#!/usr/bin/env python3
"""B4 in the repo's model: growth law of the 'tilt' mode q-1 for a barotropic fluid p = w rho on the Hayward tower.

Own derivation, three routes (all in the long-wavelength / separate-universe limit, curvature gradient neglected):
 R1. Misner-Sharp-type system quoted in k_lib.py (u_t, x_t, momentum and mass constraints, H_r^2 = s(u) - kappa):
     linearise d ln q / d ln r about q = u/x = 1.
 R2. Exact time-shift solution: on a comoving slice every shell obeys the SAME autonomous law
     dx/dt = -3(1+w) N(x) H(x) x with N = (C/x)^(w/(1+w)); hence x(t, r) = X(t + dt(r)) and
     delta ln x ~ H(x) N(x) ~ H(x) a^(3w).   lambda = d ln(H a^(3w)) / d ln a.
 R3. Canonical scalar field (not a barotropic fluid): homogeneous deviation of the kinetic energy at fixed field value,
     KG equation + the tower's Friedmann law H(rho).  Gives the same lambda with the instantaneous w.
Also: the curvature (kappa-gradient) mode, integrated growth factors, numbers for 'the same universe'.
Units: l = 1, rho_c = 1, tower Friedmann law H^2 = x/(1+x) (flat part); GR limit x -> 0.
"""
import json, math
from pathlib import Path
import sympy as sp

out = {}
x, w, q, eps, a = sp.symbols("x w q epsilon a", positive=True)
# ---------------- R1
# d ln u/dN = -3 (1 + w/q),  d ln x/dN = -(1+w) (H_par + 2 H_r)/H_r,  N = ln r along the shell
# (H_par - H_r)/H_r = (1/(2 H_r^2)) d s/d ln r,  d s/d ln r = eps^2 du/dln r = 3 eps^2 u (1/q - 1),  H_r^2 = s = u eps
dlnq_dN = -3 * (1 + w / q) + (1 + w) * (3 + sp.Rational(3, 2) * eps * (1 / q - 1))
lam1 = sp.simplify(sp.diff(dlnq_dN, q).subs(q, 1))
lam1x = sp.simplify(lam1.subs(eps, 1 / (1 + x)))
out["R1_lambda"] = str(sp.factor(lam1x))
# ---------------- R2
H = sp.sqrt(x / (1 + x))
xa = a ** (-3 * (1 + w))                                   # x(a) up to a constant
lam2 = sp.simplify((sp.diff(sp.log(H.subs(x, xa) * a ** (3 * w)), a) * a))
lam2x = sp.simplify(lam2.subs(a, x ** (-1 / (3 * (1 + w)))))
out["R2_lambda"] = str(sp.factor(sp.simplify(lam2x)))
out["R1_minus_R2"] = str(sp.simplify(lam1x - lam2x))
lam = 3 * w - sp.Rational(3, 2) * (1 + w) / (1 + x)
out["lambda_closed_form"] = "lambda(x,w) = d ln|q-1| / d ln a = 3 w - (3/2)(1+w)/(1+x)"
out["closed_form_minus_R1"] = str(sp.simplify(lam - lam1x))
# ---------------- R3 scalar field: y = phidot^2 as a function of phi; dy/dphi = -6 H(rho) sqrt(y) - 2 V'
y, V, dy, rho = sp.symbols("y V delta_y rho", positive=True)
Hf = sp.Function("H")
# linearised: d(delta y)/dphi = -6 [H'(rho) (delta y/2) sqrt(y) + H delta y/(2 sqrt y)]; dphi = sqrt(y) dtau; d ln a = H dtau
dln_dy_dlna = sp.simplify((-6 * (sp.Derivative(Hf(rho), rho) * sp.sqrt(y) / 2 + Hf(rho) / (2 * sp.sqrt(y))) * sp.sqrt(y)) / Hf(rho))
# delta_com = delta y/(2 rho); d ln rho/d ln a = -3 y/rho = -3(1+w)
wsym = sp.Symbol("w")
expr = dln_dy_dlna.subs(y, (1 + wsym) * rho) + 3 * (1 + wsym)
Hrho = sp.sqrt(rho / (1 + rho))
lam3 = sp.simplify(expr.subs(sp.Derivative(Hf(rho), rho), sp.diff(Hrho, rho)).subs(Hf(rho), Hrho))
out["R3_scalar_field_lambda"] = str(sp.factor(lam3))
out["R3_minus_closed_form"] = str(sp.simplify(lam3 - lam.subs({x: rho, w: wsym})))
# ---------------- limits and table
out["GR_limit_x_to_0"] = str(sp.factor(sp.limit(lam, x, 0)))
out["saturated_limit_x_to_inf"] = str(sp.limit(lam, x, sp.oo))
out["GR_limit_as_power_of_|H|"] = str(sp.simplify(sp.limit(lam, x, 0) / (-sp.Rational(3, 2) * (1 + w)))) + "   (equals the exponent (1-w)/(1+w) of the external text)"
out["zero_of_lambda"] = "lambda = 0 at x = (1-w)/(2w); for w >= 1 lambda > 0 for all x > 0"
tab = []
for wn, wv in (("0", 0), ("1/3", sp.Rational(1, 3)), ("1", 1), ("10", 10), ("50", 50)):
    f = lam.subs(w, wv)
    tab.append({"w": wn, "lambda(x->0) GR": float(sp.limit(f, x, 0)), "lambda(x=1)": float(f.subs(x, 1)), "lambda(x=100)": float(f.subs(x, 100)),
                "lambda(x->inf) saturated": float(sp.limit(f, x, sp.oo)), "formula": str(sp.factor(sp.simplify(f))),
                "expansion, x >> 1": "grows" if sp.limit(f, x, sp.oo) > 0 else "neutral", "contraction, x >> 1": "decays" if sp.limit(f, x, sp.oo) > 0 else "neutral",
                "expansion, x << 1": "grows" if sp.limit(f, x, 0) > 0 else ("neutral" if sp.limit(f, x, 0) == 0 else "decays"),
                "contraction, x << 1": "decays" if sp.limit(f, x, 0) > 0 else ("neutral" if sp.limit(f, x, 0) == 0 else "grows")})
out["lambda_table"] = tab
# ---------------- integrated factor in expansion from the bounce (x_b) to x = 1: q-1 ~ H a^(3w) ~ H x^(-w/(1+w))
xb = sp.Symbol("x_b", positive=True)
Gpost = sp.sqrt(sp.Rational(1, 2) / (xb / (1 + xb))) * xb ** (w / (1 + w))
out["G_post(x_b,w) local law, bounce -> x=1 (curvature at the bounce neglected)"] = str(Gpost)
chk = sp.simplify(sp.exp(sp.integrate(lam.subs(w, sp.Rational(1, 3)) / (4 * x), (x, 1, xb))) - Gpost.subs(w, sp.Rational(1, 3)))
out["check_radiation_integral_minus_formula"] = str(chk)
# ---------------- curvature mode: d(q-1)/dN = lambda (q-1) - (1+w) kappa'/(2 H^2), kappa' ~ a^-2
c_, K_ = sp.symbols("c K")
sat = sp.solve(sp.Eq(-2 * c_, 3 * w * c_ - (1 + w) * K_ / 2), c_)[0]
gr = sp.solve(sp.Eq((1 + 3 * w) * c_, -sp.Rational(3, 2) * (1 - w) * c_ - (1 + w) * K_ / 2), c_)[0]
out["curvature_mode"] = {"saturated (H = 1): q-1 = c a^-2, c =": str(sp.simplify(sat)), "GR (H^2 ~ a^(-3(1+w))): q-1 = c a^(1+3w), c =": str(sp.simplify(gr)),
                         "reading": "the curvature mode grows in a saturated CONTRACTION as a^-2 for every w; in a GR contraction it decays as a^(1+3w)"}
# ---------------- numbers
num = {}
def Gp(xbv, wv):
    return math.sqrt((1 + xbv) / (2 * xbv)) * xbv ** (wv / (1 + wv))
num["G_post local law for the numerical test"] = {f"w={wn},x_b={xbv:g}": Gp(xbv, wv) for wn, wv in (("1/3", 1 / 3), ("1", 1.0), ("10", 10.0)) for xbv in (1e4, 1e8)}
# 'same universe': today's content fixed, bounce at curvature radius l.  x_b(radiation) and N_sat from task H (recomputed in b3).
b3 = json.loads(Path("b3_xb_coincidence.json").read_text())
ell = 2201.7; lP = 1.616255e-35
x_planck = (8 * math.pi / 3) * (ell / lP) ** 2 / (8 * math.pi)      # rho_P/rho_c with rho_P = c^7/(hbar G^2): = (8 pi/3) (l/l_P)^2
# rho_c = 3 c^4/(8 pi G l^2), rho_P = c^7/(hbar G^2) = c^4/(G l_P^2)  ->  rho_P/rho_c = (8 pi/3)(l/l_P)^2
x_planck = (8 * math.pi / 3) * (ell / lP) ** 2
num["rho_Planck/rho_c"] = x_planck
scen = []
for r in b3["rows"]:
    xbr = r["x_b (mine)"]; Ns = 0.25 * math.log(xbr)
    row = {"Omega_K": r["Omega_K"], "x_b radiation": xbr, "N_sat after bounce (radiation, fixed by geometry)": Ns,
           "S1: conversion to radiation AT the bounce": [], "S2: single fluid w up to x = 1 after the bounce": []}
    for wn, wv in (("1/3", 1 / 3), ("1", 1.0), ("10", 10.0), ("50", 50.0)):
        # S1: energy density continuous at the bounce; contraction with w from x = 1 to x_b, expansion with radiation
        n_contr = math.log(xbr) / (3 * (1 + wv))
        row["S1: conversion to radiation AT the bounce"].append({
            "w (contraction)": wn, "x_b": xbr, "e-folds of saturated contraction (x from 1 to x_b)": n_contr,
            "log10 tilt factor in saturated contraction (local law)": -(wv / (1 + wv)) * math.log10(xbr) + 0.5 * math.log10(2),
            "log10 curvature-mode factor in saturated contraction a^-2": 2 * n_contr / math.log(10),
            "log10 tilt growth AFTER the bounce (radiation, x_b^(1/4)/sqrt2)": 0.25 * math.log10(xbr) - 0.5 * math.log10(2),
            "post-bounce growth changed by w?": "no"})
        # S2: the saturated expansion must still take the curvature radius from l to its value at x = 1: N_sat e-folds
        log10_xb = 3 * (1 + wv) * Ns / math.log(10)
        row["S2: single fluid w up to x = 1 after the bounce"].append({
            "w": wn, "log10 x_b = 3(1+w) N_sat / ln10": log10_xb, "above Planck density?": bool(log10_xb > math.log10(x_planck)),
            "log10 tilt growth after the bounce = 3 w N_sat/ln10 - log10 sqrt2": 3 * wv * Ns / math.log(10) - 0.5 * math.log10(2)})
    scen.append(row)
num["same_universe"] = scen
out["numbers"] = num
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
