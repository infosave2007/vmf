#!/usr/bin/env python3
"""Frequency of the homogeneous scalar mode on the radiation tracking branch (eps -> 0): own linearisation gives
delta'' - 4 delta' + delta/(s^2 x^3) = -16 x + ... (prime = d/dlna), i.e. omega^2 = H^2/(s^2 x^3) = 1/(s^2 x^2 ell^2).
The builder quotes M^2 = 2/(s^2 x^2 ell^2). Numerical test: kick the branch, count zero crossings of the deviation."""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
sv, n = 1.0, 4.0
res = {}
for x0 in (0.02, 0.05):
    def rhs(N, y):
        H, g = y
        x = x0 * math.exp(-n * N)
        return [g / (sv * H ** 3) - H, (x + g * g - H * H) / (2 * sv * H ** 4)]
    def start(kick):
        g0 = -sv * x0 ** 2
        d0 = g0 ** 2 + 4 * n * sv * x0 ** 2 * g0
        H0 = math.sqrt(x0 + d0)
        Hp = (-n * x0 - 4 * n * d0) / (2 * H0)
        return [H0, sv * H0 ** 3 * (Hp + H0) * (1 + kick)]
    span = (0, -0.05)                       # backwards, 0.05 e-folds: x changes by 22 percent
    ts = np.linspace(0, -0.05, 20001)
    a = solve_ivp(rhs, span, start(0.0), method="Radau", rtol=1e-12, atol=1e-16, t_eval=ts)
    b = solve_ivp(rhs, span, start(1e-4), method="Radau", rtol=1e-12, atol=1e-16, t_eval=ts)
    dev = b.y[1] - a.y[1]
    zc = np.where(np.diff(np.sign(dev)) != 0)[0]
    # phase integral prediction: int dN / (s x^{3/2}) between first and last crossing = pi (number of crossings - 1)
    N1, N2 = ts[zc[0]], ts[zc[-1]]
    xs = x0 * np.exp(-n * ts[zc[0]:zc[-1] + 1])
    phase_pred = abs(np.trapezoid(1 / (sv * xs ** 1.5), ts[zc[0]:zc[-1] + 1]))
    res[str(x0)] = {"crossings": int(len(zc)), "measured phase / pi": len(zc) - 1, "predicted phase / pi with omega^2 = H^2/(s^2 x^3)": phase_pred / math.pi,
                    "with the builder's factor 2 (omega^2 = 2 H^2/(s^2 x^3))": phase_pred * math.sqrt(2) / math.pi}
    print(x0, res[str(x0)])
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
