#!/usr/bin/env python3
"""Post-processing of f3c_series.json: the slow-manifold series is asymptotic (factorially growing coefficients).
Report optimal-truncation values only where the series is meaningful, and drop the out-of-range rows."""
import json
import math
from pathlib import Path

P = Path(__file__).with_name("f3c_series.json")
d = json.loads(P.read_text())
a, b = d["a_n_float"], d["b_n_float"]
out = {"a_n": d["a_n (Q = 1 + sum a_n z^n)"], "b_n": d["b_n (beta = 1 + sum b_n z^n)"], "a_n_float": a, "b_n_float": b,
       "D_over_r_series_in_z": d["D_over_r_series_in_z"],
       "coefficient_growth a_(n+1)/a_n": [a[i + 1] / a[i] for i in range(len(a) - 1)],
       "nature": "asymptotic series in z = s^2 u^3 (zero radius of convergence): the tracking branch is defined only up to terms ~ exp(-S), S = WKB exponent of the "
                 "tachyonic homogeneous mode inside the horizon, S(u) = 1/(4.5 s u^1.5) = 1/(4.5 sqrt z) (f3_static eigenvalues: proper rate 1/(s u ell))"}
rows = {}
for z in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
    terms = [a[i] * z ** (i + 1) for i in range(len(a))]
    k = min(range(len(terms)), key=lambda i: abs(terms[i]))
    Q = 1 + sum(terms[:k]) if k > 0 else 1.0
    rows[f"z={z}"] = {"terms_a_n z^n": terms, "optimal_truncation_order": k, "Q_optimal": Q, "smallest_term (error estimate)": abs(terms[k]),
                      "usable": abs(terms[0]) < 0.3 and abs(terms[k]) < 0.05, "WKB_exponent_S": 1 / (4.5 * math.sqrt(z)),
                      "u for s=0.5,1,2,4": [(z / s ** 2) ** (1 / 3) for s in (0.5, 1.0, 2.0, 4.0)]}
out["optimal_truncation"] = rows
out["leading_order_statement"] = {"D/r = 1 - 9 z + O(z^2)": "first-order estimate of the singular surface D = 0: z = 1/9, i.e. u_D = (9 s^2)^(-1/3)",
                                  "z_melt (decoupling) = s^2 (2/s)^1.5 = 2.83 sqrt(s)": {f"s={s}": s ** 2 * (2 / s) ** 1.5 for s in (0.5, 1.0, 2.0, 4.0)},
                                  "conclusion": "the melt (z ~ 2-6) lies far outside the range where a tracking branch exists (z <~ 1e-3, u <~ 0.1 s^(-2/3)); "
                                                "the interior beyond that is not determined by M alone"}
P.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:3500])
