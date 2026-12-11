#!/usr/bin/env python3
"""G step 3b: the pre-declared 'bounce vs core' test (declared.json, pre_registered_decision_rules).

Question: can ONE function G(u) (one tower, one action) give both a cosmological bounce at rho_c (simple zero G(1) = 0)
and a regular static vacuum core?  Regularity at r = 0 (u -> infinity) needs G, u G', u^2 G'' bounded; nothing forbids G(inf) < 0
(anti-de Sitter-like core).  ILLUSTRATION ONLY, chosen after the two declared towers were computed (post hoc, not a candidate):
    G_X(u) = u (1 - u)/(1 + u^2)       [F = 1 - u - u^2 + ...: same first order as both anchors].
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

OUT = Path(__file__).with_suffix(".json")
ELL = json.loads(Path(__file__).with_name("g3_tests.json").read_text())["constants"]["ell_km"]
RG = 1.32712440018e20 / 299792458.0 ** 2 / 1e3
G = lambda u: u * (1 - u) / (1 + u * u)
dG = lambda u: (1 - 2 * u - u * u) / (1 + u * u) ** 2
d2G = lambda u: 2 * (u ** 3 + 3 * u ** 2 - 3 * u - 1) / (1 + u * u) ** 3


def K_of_u(u):
    k_thph = G(u)
    k_tth = G(u) - 1.5 * u * dG(u)
    k_tr = -(-2 * G(u) + 3 * u * dG(u) + (-3 * u) * (dG(u) + 3 * u * d2G(u))) / 2
    return 4 * k_tr ** 2 + 16 * k_tth ** 2 + 4 * k_thph ** 2


us = np.concatenate([np.linspace(1e-6, 20, 400001), np.logspace(1.3, 9, 4001)])
Ks = K_of_u(us)
h = 1e-6
assert abs((G(0.7 + h) - G(0.7 - h)) / (2 * h) - dG(0.7)) < 1e-8 and abs((dG(0.7 + h) - dG(0.7 - h)) / (2 * h) - d2G(0.7)) < 1e-8
u_max = math.sqrt(2) - 1
res = {
    "function": "G_X(u) = u(1-u)/(1+u^2)  (post hoc illustration, not a declared tower)",
    "FLRW": {"bounce_at_x": 1.0, "H^2 ell^2 maximal at x": u_max, "max H^2 ell^2": G(u_max),
             "branch point of h (h' diverges, changes sign) at x": u_max, "tensor ghost window in the Horndeski lift": [u_max, 1.0]},
    "static_core": {"G(u -> inf)": -1.0, "core": "f -> 1 + r^2/ell^2 (anti-de Sitter-like, regular)", "sup ell^4 K": float(Ks.max()),
                    "argmax u": float(us[Ks.argmax()]), "ell^4 K(u -> inf)": float(Ks[-1])},
}


def f_of(r, M):
    return 1 - r * r / ELL ** 2 * G(2 * M * ELL ** 2 / r ** 3)


def fmin(M):
    rr = np.linspace(0.05, 6 * M + 5, 200001)
    return f_of(rr, M).min()


Mext = brentq(fmin, 0.5, 20.0, xtol=1e-10)
res["minimal_black_hole_mass_Msun"] = Mext / RG
res["compare"] = {"GH (Hayward)": 1.9369, "GC (qOS)": 2.2956}
res["verdict"] = ("ONE_FUNCTION_EXISTS_AS_A_CLASS: a bounce at rho_c and a regular static core are compatible in one tower (anti-de Sitter-like core), "
                  "but (1) the Hayward numbers (M_crit = 1.937, a_max(M)) are not reproduced, (2) the function is not unique (infinitely many "
                  "pure numbers), (3) any bounce needs a maximum of G, i.e. a branch point of h with a sign change of h' (tensor kinetic term "
                  "in the Horndeski lift): the C4 obstruction is structural.")
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
