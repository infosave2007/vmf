#!/usr/bin/env python3
"""B6 6.4: in the script's own continuum scaling (beta = 1/(0.1 a), a*m0 = 0.7826*a) compare the gap
with the massless control at the same beta. Own transfer matrix, no repo import."""
import json, math
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import ive
def gap(n, beta, am0):
    th = -math.pi + 2 * math.pi * np.arange(n) / n
    c = 1 - np.cos(th)
    S = beta * (1 - np.cos(th[:, None] - th[None, :])) + 0.5 * am0**2 * (c[:, None] + c[None, :])
    ev = np.sort(eigh(np.exp(-S) * (2 * math.pi / n), eigvals_only=True))[::-1]
    return -math.log(ev[1] / ev[0])
m = 0.7826
rows = []
for k in range(1, 9):
    a = 0.5 ** k
    beta = 10.0 / a
    n = 1024 if beta > 300 else 256
    g, g0 = gap(n, beta, m * a), -math.log(ive(1, beta) / ive(0, beta))
    rows.append({"a_GeV_inv": a, "beta": beta, "N": n, "m_gap_GeV": g / a, "massless_control_GeV": g0 / a,
                 "excess_over_massless_GeV": (g - g0) / a, "m_gap/0.7826": g / a / m})
out = {"input_mass_GeV": m, "rows": rows,
       "limit_massless_rotor_GeV": 0.05, "note": "free rotor gap/a -> 1/(2*beta*a) = 0.05 GeV for beta = 10/a"}
Path(__file__).with_name("m1b_f119_continuum_vs_massless.json").write_text(json.dumps(out, indent=2) + "\n")
for r in rows: print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
