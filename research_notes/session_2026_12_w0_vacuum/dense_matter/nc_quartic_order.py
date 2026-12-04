#!/usr/bin/env python3
"""Order of the negative-control (m_A = q_phi W0) one-component transition with the quartic potential.

Landau curvature at y = 0: d^2 eps/dy^2 = -lambda W0^4 + M_N^2 chi(k_F), chi = dn_s/dM|_{M=0} = g k_F^2/(4 pi^2)
-> it changes sign at k_c = 2 pi sqrt(lambda) W0^2 /(sqrt(g) M_N) (SNM, g = 4). The M^4 ln M term of the Fermi sea
(Coleman-Weinberg-like) can make the transition weakly first order; resolved here on a fine y grid near 0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import dm_core as D

HERE = Path(__file__).resolve().parent
YF = np.unique(np.concatenate([[0.0], np.geomspace(1e-7, 0.3, 4000), np.linspace(0.3, 1.2, 1500)]))


def glob(m, matter, x):
    fun = lambda yy: m.eval(matter, x * D.N0, yy)["eps"]
    e = fun(YF)
    mins = [D.refine_min(fun, YF, i, levels=5) for i in D.local_minima(e)]
    g = min(mins, key=lambda t: t[1])
    return g[0], [t[0] for t in mins]


def main():
    out = {}
    kc = 2 * math.pi * math.sqrt(D.LAM) * D.W0 ** 2 / (math.sqrt(4.0) * D.MN)
    nc = 4 * kc ** 3 / (6 * D.PI2)
    out["analytic_SNM_curvature_zero"] = {"k_c_MeV": kc, "k_c_fm": kc / D.HC, "n_c_fm3": nc / D.HC3, "n_c_over_n0": nc / D.N0}
    m = D.OneComp(pot="quartic", vec="nc")
    for matter, (lo, hi) in (("snm", (850.0, 900.0)), ("beta", (930.0, 1010.0))):
        xs = np.linspace(lo, hi, 101)
        rows = []
        for x in xs:
            y, mins = glob(m, matter, x)
            rows.append({"x": float(x), "y_glob": y, "local_minima_y": mins})
        ys = np.array([r["y_glob"] for r in rows])
        zero = np.where(ys < 1e-6)[0]
        i0 = int(zero[0]) if zero.size else None
        res = {"rows": rows[::5]}
        if i0 is not None and i0 > 0:
            res["x_first_y_zero"] = float(xs[i0])
            res["y_glob_last_nonzero"] = float(ys[i0 - 1])
            # fit y^2 ~ a (x_c - x) on the approach (second-order mean-field behaviour)
            sel = (ys > 0.02) & (np.arange(len(ys)) < i0)
            if sel.sum() > 4:
                cf = np.polyfit(xs[sel], ys[sel] ** 2, 1)
                res["y2_linear_fit_x_c"] = float(-cf[1] / cf[0])
            # bisection for the jump at fixed n
            a, b = float(xs[i0 - 1]), float(xs[i0])
            for _ in range(40):
                c = 0.5 * (a + b)
                if glob(m, matter, c)[0] > 1e-6:
                    a = c
                else:
                    b = c
            res["x_transition_fine"] = 0.5 * (a + b)
            res["y_jump_at_transition"] = glob(m, matter, a)[0]
            res["order"] = ("weakly first order (Fermi-sea M^4 ln M term), jump in y = %.2e" % res["y_jump_at_transition"]
                            if res["y_jump_at_transition"] > 1e-4 else "second order within resolution")
        out[matter] = res
        print(matter, {k: v for k, v in res.items() if k != "rows"}, flush=True)
    (HERE / "partial_nc_quartic_order.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
