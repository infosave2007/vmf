#!/usr/bin/env python3
"""N3. Constant shift Lambda of V in rho = x + 2 d x_s (1-exp(-x/x_s)), 3H^2=x(1-x). Units rho_c=1 (E_b^4)."""
import json, math
from pathlib import Path
from mpmath import mp, mpf, exp, findroot, lambertw, sqrt
mp.dps = 80
EB, MPL = mpf("2.2e16"), mpf("2.435e18"); HB = mpf("6.582119569e-25")
RC = mpf("1.05")*mpf("0.859")**4/4; L = RC/EB**4; DE = mpf("1.094055488439997e-112"); XS4 = mpf("1.5824228187682565e-115")
rho = lambda x, d, xs: x+2*d*xs*(1-exp(-x/xs))
def solve(r, d, xs):
    """x = r - 2d xs(1-exp(-x/xs)); monotone, bisection in log x"""
    lo, hi = mpf(10)**-130, r
    for _ in range(400):
        m = sqrt(lo*hi)
        if rho(m, d, xs) < r: lo = m
        else: hi = m
    return hi
o = {"Lambda_NVG_over_rho_c": float(L), "Lambda_over_rho_DE_today": float(L/DE), "orders": float(mp.log10(L/DE)),
     "1/H_if_uncancelled_microseconds": float(MPL/sqrt(RC/3)*HB*10**6)}
rows = []
for d in ("0.3", "0.5", "1", "2"):
    d = mpf(d)
    for tag, xs in (("V4 x_s=1e-3 x0", XS4), ("H1 x_s=V_freeze/(2 delta0)", DE/(2*d))):
        x = solve(DE+L, d, xs); rows.append({"case": tag, "delta0": float(d), "x_late/Lambda": float(x/L), "removed_fraction": float((L+DE-x)/L)})
    # x_s retuned to the NVG scale: cancels at high density, returns at x~x_s
    xs = (L+DE)/(2*d); x = solve(L+DE, d, xs); hot = 1000*xs
    r = hot  # radiation plus Lambda with x/x_s=1000
    xh = solve(r+L, d, xs)
    rows.append({"case": "x_s retuned to Lambda/(2 delta0) (fit)", "delta0": float(d), "x_late/Lambda": float(x/L), "removed_fraction": float((L+DE-x)/L),
        "analytic_x/x_s=W(2 delta0)": float(lambertw(2*d).real), "hot_era_removed_fraction": float((r+L-xh)/L),
        "3H^2/rho_after_transition_x<<x_s (BBN)": float(1/(1+2*d)), "T_where_step_acts_GeV": float((xs*EB**4*30/(mp.pi**2*mpf("61.75")))**mpf("0.25"))})
o["rows"] = rows
o["degeneracy"] = "V -> V+c and U -> U-c give identical equations: only V+U enters 3H^2, only U_Psi enters the constraint. A constant in U is the same tuning, not a mechanism."
o["tuning_needed"] = {"relative_precision": float(DE/L)}
o["two_step_U"] = {"needs": "a second screening step with 2 delta0' x_s' = Lambda and Lambda cancelled today", "BBN_requirement_|dG/G|<0.1_from_memory": "delta0' < 0.055", "gain": "only removes a vacuum stage that exists if W is melted below 290 MeV"}
Path(__file__).with_suffix(".json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
