"""A6 (numerical cross-check): integrate the second-order form of the repo background over several
full cycles and record the minima and maxima of a.  No symmetry is assumed in the integration.
    ell^2 H^2 = F(a) = x/(1+x) - 1/a^2,  x = C/a^4   (ell = 1)
    dH/dt = (a/2) dF/da          (from differentiating H^2 = F(a))
    d ln a/dt = H
"""
import json
import numpy as np
from scipy.integrate import solve_ivp

def run(xb, ncycles=3):
    ab2 = (1 + xb) / xb
    C = xb * ab2 ** 2
    def dF(a):
        # F = C/(a^4 + C) - a^-2
        return -4 * C * a ** 3 / (a ** 4 + C) ** 2 + 2 / a ** 3
    def rhs(t, y):
        lna, H = y
        a = np.exp(lna)
        return [H, 0.5 * a * dF(a)]
    def ev(t, y):
        return y[1]
    y0 = [0.5 * np.log(ab2), 0.0]       # start exactly at the bounce
    # rough period from quadrature is not needed: integrate long enough and collect H = 0 events
    tmax = 40.0 * np.sqrt(1 + xb)
    sol = solve_ivp(rhs, [0, tmax], y0, method="DOP853", rtol=1e-12, atol=1e-14, events=ev, dense_output=False)
    te, ye = sol.t_events[0], sol.y_events[0]
    ext = [(float(t), float(np.exp(y[0]))) for t, y in zip(te, ye) if t > 1e-9]
    ext = ext[: 2 * ncycles]
    maxima = [a for i, (t, a) in enumerate(ext) if i % 2 == 0]
    minima = [a for i, (t, a) in enumerate(ext) if i % 2 == 1]
    times = [t for t, a in ext]
    return {"x_b": xb, "a_b_exact": float(np.sqrt(ab2)), "a_max_exact": float(np.sqrt(1 + xb)),
            "maxima": maxima, "minima": minima, "times_of_H=0": times,
            "net_e_folds_per_cycle": [float(np.log(minima[i] / (np.sqrt(ab2) if i == 0 else minima[i - 1])))
                                      for i in range(len(minima))],
            "expansion_minus_contraction_duration": [float((times[2 * i] - (times[2 * i - 1] if i else 0.0))
                                                           - (times[2 * i + 1] - times[2 * i]))
                                                     for i in range(len(minima))]}
out = {"runs": [run(10.0), run(100.0), run(1.0e4)]}
json.dump(out, open("a6b_closed_bounce_ode.json", "w"), indent=1)
print(json.dumps(out, indent=1))
