#!/usr/bin/env python3
"""T3 numeric part: M4 (thermal restoration), M5 (flat FLRW scan), M6 (closed control),
M7 (loop and slow-roll estimates), M8 (sign/power comparison with the bounce law).

Own code; no import from verification/.  Writes t3_numeric.json.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

OUT = Path(__file__).resolve().parent / "t3_numeric.json"
W0, LAM, MN, MOM, GOM = 859.0, 1.05, 938.918, 782.6, 10.12
GS, Q = MN / W0, MOM / W0
GN = 6.70883e-45                         # MeV^-2
MPL = (8 * math.pi * GN) ** -0.5        # reduced Planck mass, MeV
U0 = LAM * W0 ** 4 / 4
res = {"inputs": {"W0": W0, "lambda": LAM, "g_s": GS, "q_phi": Q, "g_omega": GOM,
                  "M_reduced_MeV": MPL, "U0_MeV4": U0}}

# ------------------------------------------------------------------ M4
cT = (4 * LAM + 3 * Q ** 2) / 24 + GS ** 2 / 6        # Delta V_T = cT T^2 W^2 (massless limit at W=0)
curv_coeff = 2 * cT                                    # d2V/dW2|_0 = -lam W0^2 + 2 cT T^2
T0 = W0 * math.sqrt(LAM / curv_coeff)
gstar_nvg = 2 + 7 / 8 * 8 + 7 / 8 * 6 + 4 + 7 / 8 * 8    # gamma, e+mu, 3 nu, NVG bosons (W + massive A), p+n
teq = {}
for g in (gstar_nvg, 47.5, 61.75):
    Teq = (30 * U0 / (math.pi ** 2 * g)) ** 0.25
    rho_T0 = math.pi ** 2 / 30 * g * T0 ** 4
    teq[f"g*={g:.2f}"] = {"T_eq_MeV": Teq, "T0_over_Teq": T0 / Teq, "rho_rad(T0)/U0": rho_T0 / U0}
E_cubic = Q ** 3 / (4 * math.pi)                       # vector thermal cubic term -E T W^3
mtach = math.sqrt(LAM) * W0
H_U = math.sqrt(U0 / (3 * MPL ** 2))
res["M4_restoration"] = {
    "c_T": cT, "contributions_to_curvature_over_T2": {"scalar lambda/3": LAM / 3, "vector q^2/4": Q ** 2 / 4,
                                                       "nucleons g_s^2/3": GS ** 2 / 3},
    "T0_spinodal_MeV": T0,
    "g*_NVG_content": gstar_nvg,
    "T_eq_where_rho_rad_equals_U0": teq,
    "first_order_strength_2E/lambda": 2 * E_cubic / LAM,
    "tachyon_mass_MeV": mtach, "tachyon_time_s": 6.582119569e-22 / mtach,
    "H_at_rho_U0_MeV": H_U, "Hubble_time_at_U0_s": 6.582119569e-22 / H_U,
    "tachyon_rate_over_H": mtach / H_U,
    "sign_of_U0_in_H2": "+U(0)/(3M^2): H^2 = (rho_rad + U(0))/(3M^2) in the restored phase",
    "B5_pass": bool(T0 < min(v["T_eq_MeV"] for v in teq.values())),
}
print("M4: T0 =", T0, "T_eq:", {k: round(v["T_eq_MeV"], 1) for k, v in teq.items()})

# ------------------------------------------------------------------ M5 flat scan (units W0 = 1)
def U(w):
    return LAM * (w * w - 1) ** 2 / 4
def dU(w):
    return LAM * w * (w * w - 1)

def make_rhs(Mr, r0, n0, k):
    # y = [ln a, adot/a * ... ] use y = [a, adot, W, Wdot]
    def comps(y):
        a, ad, w, wd = y
        nB = n0 / a ** 3
        rr = r0 / a ** 4
        rV = GOM ** 2 * nB ** 2 / (2 * Q ** 2 * w ** 2) if n0 > 0 else 0.0
        rN = GS * w * nB
        rho = 0.5 * wd ** 2 + rV + U(w) + rN + rr
        p = 0.5 * wd ** 2 + rV - U(w) + rr / 3
        return rho, p, nB
    def rhs(t, y):
        a, ad, w, wd = y
        rho, p, nB = comps(y)
        add = -a * (rho + 3 * p) / (6 * Mr ** 2)          # independent of k in GR
        H = ad / a
        force = -dU(w) - GS * nB + (GOM ** 2 * nB ** 2 / (Q ** 2 * w ** 3) if n0 > 0 else 0.0)
        return [ad, add, wd, -3 * H * wd + force]
    return rhs, comps

rng = np.random.default_rng(20261211)
scan = {"runs": 0, "H_sign_flips_minus_to_plus": 0, "H_sign_flips_plus_to_minus_backward": 0,
        "max_Hdot_over_rho_scale": -1e99, "max_constraint_violation": 0.0, "max_density_ratio_reached": 0.0}
for Mr in (3.0, 10.0, 30.0):
    for i in range(100):
        w = rng.uniform(0.05, 3.0); wd = rng.uniform(-2, 2)
        r0 = 10 ** rng.uniform(-3, 2); n0 = 10 ** rng.uniform(-4, 0) if rng.random() < 0.7 else 0.0
        rhs, comps = make_rhs(Mr, r0, n0, 0)
        rho0 = comps([1.0, 0, w, wd])[0]
        H0 = math.sqrt(rho0 / (3 * Mr ** 2))
        contracting = bool(rng.random() < 0.5)
        # contracting: integrate forward with H<0 ; expanding: integrate backward with H>0
        y0 = [1.0, -H0 if contracting else H0, w, wd]
        direction = 1.0 if contracting else -1.0
        def blow(t, y, _c=comps, _r=rho0):
            return 1e8 - _c(y)[0] / _r
        blow.terminal = True
        def acrit(t, y):
            return y[0] - 1e-3
        acrit.terminal = True
        tspan = (0.0, direction * 200.0 / H0)
        sol = solve_ivp(rhs, tspan, y0, method="DOP853", rtol=1e-10, atol=1e-13,
                        events=[blow, acrit], dense_output=False, max_step=0.05)
        a, ad = sol.y[0], sol.y[1]
        Hs = ad / a
        rhos = np.array([comps(sol.y[:, j])[0] for j in range(sol.y.shape[1])])
        cons = np.abs(3 * Mr ** 2 * Hs ** 2 - rhos) / rhos
        # dH/dt from the evolved a(t) (finite differences of H on the solver grid)
        tt = sol.t
        Hdot = np.gradient(Hs, tt)
        scale = rhos / (2 * Mr ** 2)
        scan["runs"] += 1
        scan["max_Hdot_over_rho_scale"] = max(scan["max_Hdot_over_rho_scale"], float(np.max(Hdot[2:-2] / scale[2:-2])))
        scan["max_constraint_violation"] = max(scan["max_constraint_violation"], float(np.max(cons)))
        scan["max_density_ratio_reached"] = max(scan["max_density_ratio_reached"], float(rhos.max() / rho0))
        if contracting and np.any(Hs > 0):
            scan["H_sign_flips_minus_to_plus"] += 1
        if (not contracting) and np.any(Hs < 0):
            scan["H_sign_flips_plus_to_minus_backward"] += 1
scan["B1_pass"] = bool(scan["H_sign_flips_minus_to_plus"] > 0 or scan["max_Hdot_over_rho_scale"] > 1e-8)
res["M5_flat_scan"] = scan
print("M5:", scan)

# ------------------------------------------------------------------ M6 closed control
def closed_run(Mr, w_init, frac_rad, n_hubble=60.0):
    rho_s = U(w_init)
    r0_at_a0 = frac_rad * rho_s
    rho0 = rho_s + r0_at_a0
    a0 = math.sqrt(3 * Mr ** 2 / rho0)          # H = 0 with k = +1
    r0 = r0_at_a0 * a0 ** 4
    rhs, comps = make_rhs(Mr, r0, 0.0, 1)
    Hsc = math.sqrt(rho0 / (3 * Mr ** 2))
    def crunch(t, y):
        return y[0] - a0 / 30
    crunch.terminal = True
    def grew(t, y):
        return y[0] - 10 * a0
    grew.terminal = True
    sol = solve_ivp(rhs, (0, n_hubble / Hsc), [a0, 0.0, w_init, 0.0], method="DOP853", rtol=1e-10,
                    atol=1e-14 * a0, events=[crunch, grew], max_step=0.02 / max(1.0, math.sqrt(LAM) * max(1, w_init)))
    a = sol.y[0]
    out = {"M_over_W0": Mr, "W_init_over_W0": w_init, "rad_fraction": frac_rad,
           "add_at_bounce_over_a0_H2": float(rhs(0, [a0, 0, w_init, 0])[1] / (a0 * Hsc ** 2)),
           "a_max_over_a0": float(a.max() / a0),
           "crunched": bool(len(sol.t_events[0]) > 0),
           "t_crunch_in_Hubble_units": float(sol.t_events[0][0] * Hsc) if len(sol.t_events[0]) else None,
           "grew_10x": bool(len(sol.t_events[1]) > 0),
           "rho_b_over_M4": rho0 / Mr ** 4}
    return out

closed = []
for Mr in (3.0, 10.0, 30.0):
    for dw in (1e-2, 1e-6):
        for fr in (0.0, 0.5):
            closed.append(closed_run(Mr, dw, fr))
big = []
for mult in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
    big.append(closed_run(10.0, mult * 10.0, 0.0, n_hubble=400.0))
# ---- M6b: averaged (virial) equation of state of the oscillating W field, valid for H << m (physical: H/m ~ 1e-19)
from scipy.integrate import quad
def w_of_e(e):
    """<p>/rho for the radial field oscillating with energy e*U0 in U = U0 (x^2-1)^2, x = W/W0 (scale free)."""
    Ux = lambda x: (x * x - 1) ** 2
    if e < 1:
        xl, xr, pts = math.sqrt(1 - math.sqrt(e)), math.sqrt(1 + math.sqrt(e)), None
    else:
        xl, pts = -math.sqrt(1 + math.sqrt(e)), [0.0]
        xr = -xl
    num = quad(lambda x: math.sqrt(max(2 * (e - Ux(x)), 0.0)), xl, xr, limit=800, points=pts)[0]
    den = quad(lambda x: 1 / math.sqrt(max(2 * (e - Ux(x)), 1e-300)), xl, xr, limit=800, points=pts)[0]
    return (num / den) / e - 1          # rho + p = <Wdot^2>
deltas = np.logspace(-14, math.log10(0.6), 220)
tab_lo = np.array([w_of_e(1 - d) for d in deltas])
tab_hi = np.array([w_of_e(1 + d) for d in deltas])
def w_interp(e):
    d = abs(e - 1)
    if d < deltas[0]:
        return -1.0 + (1 + (tab_lo[0] if e < 1 else tab_hi[0])) * math.log(deltas[0]) / math.log(max(d, 1e-300))
    tab = tab_lo if e < 1 else tab_hi
    return float(np.interp(math.log(d), np.log(deltas), tab))
window = [float(1 - deltas[np.argmin(np.abs(tab_lo + 1/3))]), float(1 + deltas[np.argmin(np.abs(tab_hi + 1/3))])]
def averaged_closed(e_b):
    """closed FLRW + fluid w(e) started at H=0, rho=e_b U0. Returns ln(a_max/a_b) (time symmetric)."""
    if w_interp(e_b) >= -1/3:
        return None
    def f(N, y):          # y = [ln e, ln F], F = rho a^2 / (3 M^2)
        e = math.exp(y[0]); w = w_interp(e)
        return [-3 * (1 + w), -1 - 3 * w]
    def back(N, y):
        return y[1] + 1e-12 if N > 1e-9 else 1.0
    back.terminal = True; back.direction = -1
    sol = solve_ivp(f, (0, 50), [math.log(e_b), 0.0], rtol=1e-10, atol=1e-13, events=back, max_step=1e-3)
    return float(sol.t_events[0][0]) if len(sol.t_events[0]) else float("nan")
eb_grid = list(1 + np.concatenate([-np.logspace(-12, math.log10(1 - window[0]) - 1e-3, 40),
                                    np.logspace(-12, math.log10(window[1] - 1) - 1e-3, 40)]))
avg_rows = [(e, averaged_closed(e)) for e in eb_grid]
avg_rows = [(e, n) for e, n in avg_rows if n is not None]
best = max(avg_rows, key=lambda r: r[1])
# check against the direct M = 30 run with dW = 1e-2 (e_b = (1 - 1e-4)^2)
e_chk = (1 - 1e-4) ** 2
direct = [r for r in closed if r["M_over_W0"] == 30.0 and r["W_init_over_W0"] == 1e-2 and r["rad_fraction"] == 0.0][0]
# large-field threshold for 10x growth (pure quartic is scale free in W/M, so the threshold in W/M is universal)
lo, hi = 5.0, 6.0
for _ in range(7):
    mid = 0.5 * (lo + hi)
    if closed_run(10.0, mid * 10.0, 0.0, n_hubble=400.0)["grew_10x"]:
        hi = mid
    else:
        lo = mid
res["M6_closed"] = {
    "hilltop_runs": closed,
    "large_field_runs_M=10W0": big,
    "averaged_EOS": {"w_at_1-1e-4": w_interp(1 - 1e-4), "w_at_1-1e-12": w_interp(1 - 1e-12),
                     "SEC_violating_window_rho/U0": window,
                     "max_ln_amax_over_ab": best[1], "at_rho_b/U0": best[0],
                     "max_amax_over_ab": math.exp(best[1]),
                     "check_e_b=(1-1e-4)^2": {"averaged_amax/ab": math.exp(averaged_closed(e_chk)),
                                              "direct_M30_amax/ab": direct["a_max_over_a0"]},
                     "note": "universal (independent of lambda, W0, M) for H << m; the solution oscillates between a_b and a_max (Einstein-static-like), never grows 10x"},
    "large_field_threshold_W_over_M_for_10x": [lo, hi],
    "large_field_rho_b_over_M4_at_threshold": LAM * hi ** 4 / 4,
    "B6_hilltop_pass": bool(any(r["grew_10x"] for r in closed) or math.exp(best[1]) >= 10),
    "B6_large_field_10x": [r["W_init_over_W0"] for r in big if r["grew_10x"]],
    "B6_large_field_rho_fixed_by_action": False,
}
print("M6b averaged: window", window, "max a_max/a_b", math.exp(best[1]), "at e_b", best[0],
      "check", res["M6_closed"]["averaged_EOS"]["check_e_b=(1-1e-4)^2"], "large-field threshold", lo, hi)
print("M6 hilltop a_max/a0-1:", [(r["M_over_W0"], r["W_init_over_W0"], round(r["a_max_over_a0"] - 1, 8), r["crunched"]) for r in closed])
print("M6 large field:", [(r["W_init_over_W0"], r["grew_10x"], round(r["a_max_over_a0"], 3), r["crunched"]) for r in big])

# ------------------------------------------------------------------ M7
Nfields = 4 + 8                                          # bosonic + fermionic dof coupled in NVG
res["M7_estimates"] = {
    "loop_curvature_correction_at_U0": Nfields * U0 / (48 * math.pi ** 2 * MPL ** 4),
    "slow_roll_min_W_over_M": 2 * math.sqrt(2),
    "slow_roll_min_rho_over_M4": 16 * LAM,
    "slow_roll_min_rho_over_U0": 16 * LAM * MPL ** 4 / U0,
    "eta_at_hilltop": 4 * MPL ** 2 / W0 ** 2,
    "P_zeta_at_W=2sqrt2M": LAM * (2 * math.sqrt(2)) ** 6 / (768 * math.pi ** 2),
    "P_zeta_observed": 2.1e-9,
}

# ------------------------------------------------------------------ M8 sign/power
rows = {}
for name, rc in {"U_W(0)=lambda W0^4/4": U0, "W0^4": W0 ** 4}.items():
    rho = rc / 2
    rows[name] = {"rho_c_MeV4": rc,
                  "law_correction_3M2dH2_at_rho_c/2": -rho ** 2 / rc,
                  "NVG_restored_correction_3M2dH2": +U0,
                  "NVG_broken_phase_correction": 0.0,
                  "ratio_NVG/law": U0 / (-rho ** 2 / rc)}
res["M8_sign_power"] = rows
res["B2_rho_unbounded"] = {"statement": "radiation-dominated NVG plasma: rho+p = (4/3) rho at T >> T0, rho ~ a^-4 for all a; dW/dt etc. cannot cap rho because every NVG contribution to rho is >= 0 and to rho+p is >= 0",
                           "max_density_ratio_reached_in_scan": scan["max_density_ratio_reached"]}

OUT.write_text(json.dumps(res, indent=2))
print("wrote", OUT)
