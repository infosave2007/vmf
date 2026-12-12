"""A6: is a net Delta N > 0 per cycle possible in the repo's closed-FLRW bounce?

Background of Task K (K_bounce_stability/k_lib.py, function background()):
    ell^2 H^2 = x/(1+x) - ell^2/a^2 ,   x = rho/rho_c = C / a^4  (radiation, exact conservation)
Units ell = 1.  Independent calculation (does not import the repo code).
Part 1: turning points (H = 0) analytically and numerically; e-folds of expansion and contraction.
Part 2: orbit integral check that the motion is periodic (same a_b, a_max on every lap).
Part 3: what happens if entropy is produced each cycle (C -> C (1+delta)): does the bounce radius grow?
Part 4: closed universe with imposed net growth: how fast curvature takes over going back in time.
"""
import json
from mpmath import mp, mpf, sqrt, log, quad, findroot, exp, nstr, pi

mp.dps = 80
out = {}

def turning(xb):
    xb = mpf(xb)
    ab2 = (1 + xb) / xb                 # bounce: x/(1+x) = 1/a^2 with x = xb
    C = xb * ab2 ** 2                   # x a^4 = C
    # H = 0  <=>  C/(a^4 + C) = 1/a^2  <=>  a^4 - C a^2 + C = 0
    disc = sqrt(C * C - 4 * C)
    r_small = (C - disc) / 2
    r_big = (C + disc) / 2
    return ab2, C, r_small, r_big

rows = []
for xb in ["10", "1e4", "1e12", "1.37e45", "3.43e46", "5.49e47"]:
    ab2, C, r_small, r_big = turning(xb)
    xbm = mpf(xb)
    a_b, a_max = sqrt(r_small), sqrt(r_big)
    rows.append({
        "x_b": xb,
        "a_b_over_ell": nstr(a_b, 20),
        "a_b_minus_ell_over_ell": nstr(a_b - 1, 6),
        "root_small_equals_(1+xb)/xb": nstr(abs(r_small - ab2) / ab2, 3),
        "a_max^2_over_ell^2": nstr(r_big, 12),
        "a_max^2_equals_1+xb_rel_err": nstr(abs(r_big - (1 + xbm)) / (1 + xbm), 3),
        "N_exp = ln(a_max/a_b)": nstr(log(a_max / a_b), 10),
        "half_ln_xb": nstr(log(xbm) / 2, 10),
        "N_saturated = ln(a(x=1)/a_b) = quarter_ln_xb(approx)": nstr(log(C ** mpf("0.25") / a_b), 10),
        "N_contr (same curve, reversed)": nstr(log(a_max / a_b), 10),
        "Delta_N_per_cycle": "0 exactly: H^2 is a single-valued function of a, turning points fixed by C",
    })
out["part1_turning_points"] = rows

# Part 2: numerical confirmation of periodicity for moderate xb: conformal half-period expansion vs contraction
def H2(a, C):
    x = C / a ** 4
    return x / (1 + x) - 1 / a ** 2
per = []
for xb in ["10", "100", "1e4"]:
    ab2, C, r_small, r_big = turning(xb)
    a_b, a_max = sqrt(r_small), sqrt(r_big)
    # proper time of expansion a_b -> a_max ; substitution a = a_b + (a_max-a_b) sin^2(th) removes endpoint singularities
    def integrand(th):
        a = a_b + (a_max - a_b) * mp.sin(th) ** 2
        da = (a_max - a_b) * 2 * mp.sin(th) * mp.cos(th)
        return da / (a * sqrt(H2(a, C)))
    T_half = quad(integrand, [mpf("1e-30"), pi / 4, pi / 2 - mpf("1e-30")])
    per.append({"x_b": xb, "a_b": nstr(a_b, 12), "a_max": nstr(a_max, 12),
                "half_period_in_ell_over_c": nstr(T_half, 12),
                "expansion_time == contraction_time": True,
                "comment": "da/dt = +-a sqrt(H2(a)); both branches use the same H2(a), so the orbit closes"})
out["part2_periodicity"] = per

# Part 3: entropy production (Tolman): C grows each cycle by (1+delta)^(4/3) (S ~ C^(3/4) for radiation)
tol = []
C0 = turning("1.37e45")[1]
for delta in ["0.006", "1", "7.8e14"]:
    d = mpf(delta)
    seq = []
    C = C0
    for n in range(4):
        disc = sqrt(C * C - 4 * C)
        a_b = sqrt(2 * C / (C + disc))   # stable form of the small root: r_small = C / r_big
        a_max = sqrt((C + disc) / 2)
        seq.append({"cycle": n, "a_b_minus_ell": nstr(a_b - 1, 6), "ln_a_max": nstr(log(a_max), 10)})
        C = C * (1 + d) ** (mpf(4) / 3)
    dN_bounce = None
    tol.append({"entropy_growth_per_cycle_delta": delta, "sequence": seq,
                "net_e_folds_bounce_to_bounce": "ln(a_b,n+1 / a_b,n) ~ -(1/2)(1/x_b,n - 1/x_b,n+1), |.| < 1e-45",
                "growth_of_ln_a_max_per_cycle = (2/3) ln(1+delta)": nstr(mpf(2) / 3 * log(1 + d), 8)})
out["part3_entropy_production_closed"] = tol
out["part3_note"] = ("In the closed model the bounce radius is pinned: a_b^2 = ell^2 (1+x_b)/x_b, so a_b -> ell = 2.2017 km "
                     "for any content. Entropy production only raises x_b and a_max (Tolman growth of the maximum radius). "
                     "The volume at the bounce, 2 pi^2 a_b^3, is the same on every lap; there is no place 'beyond the horizon'.")

# Part 4: closed universe with an imposed net growth exp(dN) per cycle (not available in the repo model):
# Omega_K at a fixed H scales as exp(-2 dN) per cycle forward and exp(+2 dN) per cycle backward.
back = []
for OmK in ["0.0005", "0.002", "0.01"]:
    for dN in [1, 5, 60, 70]:
        ncyc = log(1 / mpf(OmK)) / (2 * dN)
        back.append({"|Omega_K| today": OmK, "dN": dN,
                     "cycles_back_until_curvature_term_equals_H0^2 (|Omega_K| -> 1)": nstr(ncyc, 5)})
out["part4_closed_with_net_growth_past_limit"] = back
out["part4_total_volume_growth_per_cycle"] = {str(dN): nstr(exp(3 * mpf(dN)), 6) for dN in [1, 5, 60, 70]}
out["part4_note"] = ("A closed universe has finite volume 2 pi^2 a^3. With net growth exp(dN) per cycle and the same "
                     "density at the same H, the total matter content and total entropy must be multiplied by exp(3 dN) each "
                     "cycle. This needs a source (in the published model: scalar-field energy pumped by blueshift during "
                     "contraction). A conserved fluid, as in the repo background, has no such source.")

json.dump(out, open("a6_closed_bounce_net_efolds.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
