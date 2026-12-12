"""A1/A3: fixed point of S_n = gamma S_{n-1} + u and the table gamma = exp(-3 dN).
Independent recomputation, 60 significant digits. No fitting."""
import json
import sympy as sp
from mpmath import mp, mpf, exp, nstr

mp.dps = 120

# --- A1: closed form and fixed point (symbolic) ---
g, u, S0 = sp.symbols('gamma u S_0')
n = sp.symbols('n', integer=True, nonnegative=True)
closed = g**n * S0 + u * (1 - g**n) / (1 - g)
# check closed form satisfies the recurrence and the initial condition
rec_residual = sp.simplify(closed.subs(n, n + 1) - (g * closed + u))
init_residual = sp.simplify(closed.subs(n, 0) - S0)
Sstar = sp.solve(sp.Eq(sp.Symbol('S'), g * sp.Symbol('S') + u), sp.Symbol('S'))[0]
# gamma = 1 case: S_n = S0 + n u (linear growth, no fixed point unless u = 0)
g1 = sp.simplify(sp.limit(closed, g, 1))
# numeric iteration check
def iterate(gv, uv, s0, N):
    s = mpf(s0)
    for _ in range(N):
        s = gv * s + uv
    return s
num_checks = []
for gv, s0 in [(mpf('0.5'), 0), (mpf('0.9'), 1000), (exp(-3), 0), (exp(-3), 1e6)]:
    it = iterate(gv, mpf(1), s0, 400)
    num_checks.append({"gamma": nstr(gv, 12), "S0": s0, "S_400": nstr(it, 15),
                       "u/(1-gamma)": nstr(1 / (1 - gv), 15),
                       "abs_diff": nstr(abs(it - 1 / (1 - gv)), 5)})
# number of cycles to come within 1 per cent of S* from S0 = 0: gamma^n < 0.01
# --- A3: table ---
quoted = {0: {"gamma": "1", "Sstar_over_dS": "inf", "regions": "1"},
          1: {"gamma": "0.0498", "Sstar_over_dS": "1.0524", "regions": "20"},
          5: {"gamma": "3.06e-7", "Sstar_over_dS": "1.0000003", "regions": "3.27e6"},
          60: {"gamma": "6.71e-79", "Sstar_over_dS": "1.0000000", "regions": "1.49e78"}}
rows = []
for dN in [0, 1, 5, 60]:
    gam = exp(-3 * mpf(dN))
    reg = exp(3 * mpf(dN))
    ratio = None if dN == 0 else 1 / (1 - gam)
    rows.append({"dN": dN,
                 "gamma": nstr(gam, 8),
                 "Sstar_over_dS": "inf (no fixed point)" if ratio is None else nstr(ratio, 12),
                 "Sstar_over_dS_minus_1": None if ratio is None else nstr(ratio - 1, 6),
                 "regions_exp3dN": nstr(reg, 8),
                 "quoted": quoted[dN]})
# other dilution choices for comparison (bookkeeping sensitivity)
alt = []
for dN in [1, 5, 60]:
    alt.append({"dN": dN,
                "fixed_physical_volume_gamma_exp(-3dN)": nstr(exp(-3 * mpf(dN)), 6),
                "comoving_volume_gamma": "1 (no dilution: entropy per comoving volume only grows)",
                "area_like_gamma_exp(-2dN)": nstr(exp(-2 * mpf(dN)), 6)})
out = {"A1": {"closed_form": str(closed),
              "recurrence_residual": str(rec_residual),
              "initial_residual": str(init_residual),
              "fixed_point": str(Sstar),
              "gamma_to_1_limit": str(g1),
              "numeric_iteration": num_checks,
              "note": "fixed point attracts iff |gamma| < 1; for gamma = 1 S_n = S0 + n u grows linearly"},
       "A3_table": rows, "alt_bookkeeping": alt}
json.dump(out, open("a1_a3_recurrence_table.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
