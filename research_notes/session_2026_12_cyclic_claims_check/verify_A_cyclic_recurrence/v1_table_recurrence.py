"""Verifier, A1 + A3.  Independent route (no mpmath, no sympy closed form, nothing imported from the checker).
A3: python `decimal` with 150 digits; exp via Decimal.exp; S*/dS - 1 via the geometric series gamma + gamma^2 + ...
A1: (i) brute-force iteration in exact rational arithmetic (fractions) against the fixed point,
    (ii) the affine map as a 2x2 matrix [[gamma, u], [0, 1]]: eigenvalues and the eigenvector of eigenvalue 1,
    (iii) gamma = 1: linear growth, no fixed point.
"""
import json
from decimal import Decimal, getcontext
from fractions import Fraction
import numpy as np

getcontext().prec = 150
out = {}

# ---------------- A3 ----------------
quoted = {0: ("1", "inf", "1"), 1: ("0.0498", "1.0524", "20"), 5: ("3.06e-7", "1.0000003", "3.27e6"),
          60: ("6.71e-79", "1.0000000", "1.49e78")}
rows = []
for dN, (qg, qs, qr) in quoted.items():
    g = (Decimal(-3) * Decimal(dN)).exp()
    reg = (Decimal(3) * Decimal(dN)).exp()
    if dN == 0:
        row = {"dN": 0, "gamma": "1", "Sstar_over_dS": "no fixed point (1/(1-gamma) diverges)", "regions": "1"}
        ok = True
    else:
        # S*/dS - 1 = gamma/(1-gamma) = sum_{k>=1} gamma^k  (series, independent of the division formula)
        ser = sum(g ** k for k in range(1, 400))
        direct = g / (1 - g)
        row = {"dN": dN, "gamma": f"{g:.10E}", "Sstar_over_dS_minus_1": f"{ser:.10E}",
               "series_vs_division_abs_diff": f"{abs(ser - direct):.3E}",
               "Sstar_over_dS": f"{(1 + ser):.12f}", "regions_exp(3dN)": f"{reg:.10E}"}
        ok_g = abs(g - Decimal(qg)) / g < Decimal("0.005")
        nd = len(qs.split(".")[1])
        ok_s = round(1 + ser, nd) == Decimal(qs)
        ok_r = abs(reg - Decimal(qr)) / reg < Decimal("0.005")
        ok = bool(ok_g and ok_s and ok_r)
        row.update({"gamma_matches_quoted": bool(ok_g), "Sstar_matches_quoted_to_digits": bool(ok_s),
                    "regions_match_quoted": bool(ok_r)})
    row["quoted"] = {"gamma": qg, "Sstar_over_dS": qs, "regions": qr}
    row["all_match"] = ok
    rows.append(row)
out["A3_table"] = rows
# values the checker quotes for the paper's own e-folds
extra = {}
for dN in ["67.6", "70", "69.3069"]:
    g = (Decimal(-3) * Decimal(dN)).exp()
    extra[dN] = {"gamma": f"{g:.4E}", "regions": f"{(1 / g):.4E}"}
out["A3_extra_paper_efolds"] = extra
out["A2_e210"] = f"{Decimal(210).exp():.5E}"
out["A2_volume_ratio_(1e28/0.004)^3"] = f"{(Decimal('1e28') / Decimal('0.004')) ** 3:.5E}"
out["A2_ln(1e28/0.004)"] = f"{(Decimal('1e28') / Decimal('0.004')).ln():.6f}"

# ---------------- A1 ----------------
a1 = {}
# (i) exact rational iteration
for gam, u, s0 in [(Fraction(1, 2), Fraction(3), Fraction(100)), (Fraction(9, 10), Fraction(1), Fraction(0)),
                   (Fraction(-3, 4), Fraction(2), Fraction(5)), (Fraction(1, 20), Fraction(7), Fraction(1, 3))]:
    s = s0
    star = u / (1 - gam)
    errs = []
    for n in range(1, 61):
        s = gam * s + u
        errs.append(s - star)
    # exact statement: S_n - S* = gamma^n (S_0 - S*)
    exact_ok = all(errs[n - 1] == gam ** n * (s0 - star) for n in range(1, 61))
    a1[f"gamma={gam}, u={u}, S0={s0}"] = {"S_star": str(star), "S_n - S* == gamma^n (S_0 - S*) exactly for n<=60": exact_ok,
                                          "|S_60 - S*|": float(abs(errs[-1]))}
# (ii) matrix form
mat = {}
for gam, u in [(0.049787068367863944, 1.0), (0.9, 2.5), (1.0, 1.0), (1.2, 1.0)]:
    M = np.array([[gam, u], [0.0, 1.0]])
    ev, vec = np.linalg.eig(M)
    entry = {"eigenvalues": [float(x) for x in ev]}
    if abs(gam - 1.0) > 1e-12:
        i = int(np.argmin(abs(ev - 1.0)))
        v = vec[:, i] / vec[1, i]
        entry["fixed_point_from_eigenvector"] = float(v[0])
        entry["u/(1-gamma)"] = u / (1 - gam)
        entry["attracting"] = bool(abs(gam) < 1)
    else:
        entry["note"] = "defective matrix (Jordan block): S_n = S_0 + n u, no fixed point"
        s = 0.0
        for n in range(1000):
            s = gam * s + u
        entry["S_1000 with S_0 = 0, u = 1"] = s
    mat[f"gamma={gam}"] = entry
a1["matrix_form"] = mat
# (iii) the Tolman-type case in two book-keepings (see v3 for the closed model): comoving sum grows without bound
a1["gamma=1 exact"] = {"S_n": "S_0 + n u (Fraction check)", "check": all(
    (lambda n: sum([Fraction(3)] * n, Fraction(10)) == Fraction(10) + 3 * n)(n) for n in range(0, 50))}
out["A1"] = a1

# comoving book-keeping numbers quoted by the checker for dN = 1: 1, 21.1, 424.5, 8527.6
e3 = Decimal(3).exp()
com = [sum(e3 ** k for k in range(n + 1)) for n in range(4)]
out["A2_comoving_growth_dN=1"] = [f"{c:.4f}" for c in com]
json.dump(out, open("v1_table_recurrence.json", "w"), indent=1)
print(json.dumps(out, indent=1))
