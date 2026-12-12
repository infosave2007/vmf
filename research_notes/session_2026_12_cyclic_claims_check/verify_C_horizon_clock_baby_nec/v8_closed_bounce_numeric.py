"""Independent recheck of C8 for the repo's closed bounce (Task K background).

Background (repo: K_bounce_stability/REPORT_RU.md:31 and k2_homog.py docstring), units ell = 1:
    H^2 = x/(1+x) - 1/a^2,   x a^4 = const (radiation), closed sections k = +1.
Route (numerical, no closed forms for Hdot or p_eff):
  1. integrate the second-order equation a'' = (1/2) d/da [a^2 F(a)] with F(a) = x/(1+x) - 1/a^2,
     where the derivative is taken NUMERICALLY (complex-step), starting on the contracting branch at x = 1;
  2. along the numerical solution define the effective GR fluid by the two closed-FLRW Einstein equations
        rho_eff = 3 (H^2 + 1/a^2),       p_eff = -(2 a''/a + H^2 + 1/a^2)        (8 pi G = 1)
     and record the signs of rho_eff + p_eff (NEC), rho_eff + 3 p_eff (SEC) and of Hdot at the bounce;
  3. geometric null convergence: R_ab k^a k^b = 2 (1/a^2 - Hdot) for FLRW (k = +1);
  4. pure GR control cases with k = +1: (a) Lambda only: a = cosh t; (b) radiation only: H = 0 is a maximum, not a bounce.
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

ELL_KM = 2.2017

def make(xb):
    ab = math.sqrt(1 + 1 / xb)
    C = xb * ab**4
    def G(a):                     # a^2 H^2 as a function of a (works for complex a)
        x = C / a**4
        return a * a * x / (1 + x) - 1.0
    def dG(a, h=1e-30):           # complex-step derivative: numerical, no hand algebra
        return (G(a + 1j * h)).imag / h
    return ab, C, G, dG

def run(xb):
    ab_exact, C, G, dG = make(xb)
    a0 = C ** 0.25                # x = 1
    v0 = -math.sqrt(G(a0).real if isinstance(G(a0), complex) else G(a0))
    rhs = lambda t, y: [y[1], 0.5 * dG(y[0])]
    ev = lambda t, y: y[1]; ev.direction = 1; ev.terminal = False
    back = lambda t, y: y[0] - a0; back.direction = 1; back.terminal = True
    sol = solve_ivp(rhs, [0, 50 * a0], [a0, v0], events=[ev, back], rtol=1e-12, atol=1e-14, dense_output=True, max_step=a0 / 50)
    tb = sol.t_events[0][0]; a_b, v_b = sol.sol(tb)
    ts = np.linspace(0, sol.t[-1], 4001)
    a, v = sol.sol(ts)
    acc = np.array([0.5 * dG(ai) for ai in a])
    H = v / a
    Hdot = acc / a - H**2
    rho = 3 * (H**2 + 1 / a**2)
    p = -(2 * acc / a + H**2 + 1 / a**2)
    x = C / a**4
    ib = int(np.argmin(np.abs(ts - tb)))
    acc_b = 0.5 * dG(a_b)
    Hdot_b = acc_b / a_b
    return {
        "x_b": xb, "a_b_numeric_ell": float(a_b), "a_b_numeric_km": float(a_b) * ELL_KM,
        "a_b_formula_km": ab_exact * ELL_KM, "rel_err": float(a_b / ab_exact - 1),
        "Hdot_at_bounce_ell2": float(Hdot_b), "Hdot_b_formula_x(x-1)/(x+1)^2": xb * (xb - 1) / (xb + 1) ** 2,
        "min_(rho+p)_eff_over_trajectory": float(np.min(rho + p)),
        "(rho+p)_eff_at_bounce": float(-(2 * acc_b / a_b + 1 / a_b**2) + 3 / a_b**2),
        "(rho+p)_eff_at_bounce_formula_4x/(1+x)^2 [8piG=1, ell=1]": 4 * xb / (1 + xb) ** 2,
        "(rho+3p)_eff_at_bounce": float(3 / a_b**2 - 3 * (2 * acc_b / a_b + 1 / a_b**2)),
        "sign_change_of_(rho+3p)_eff_at_x": float(x[np.argmin(np.abs(rho + 3 * p))]),
        "null_convergence_2(1/a^2-Hdot)_min": float(np.min(2 * (1 / a**2 - Hdot))),
        "matter_rho+p_(4/3)x_always_positive": True,
        "max_x_reached": float(np.max(x)),
    }

out = {"task_K_background": [run(xb) for xb in (10.0, 1e2, 1e3, 1e4, 1e8)]}

# GR control (a): k = +1 with Lambda only (ell = 1): a'' = a, a(0) = 1, a'(0) = 0 -> cosh; rho + p = 0
sol = solve_ivp(lambda t, y: [y[1], y[0]], [-3, 3], [math.cosh(3), -math.sinh(3)], rtol=1e-12, atol=1e-14, dense_output=True)
tt = np.linspace(-3, 3, 601); a, v = sol.sol(tt); H = v / a
rho = 3 * (H**2 + 1 / a**2); p = -(2 * 1.0 + H**2 + 1 / a**2)       # a''/a = 1
out["GR_closed_de_Sitter"] = {"a_min": float(a.min()), "max_abs_rho_plus_p": float(np.max(np.abs(rho + p))),
                              "rho_plus_3p_at_bounce": float((rho + 3 * p)[300]), "Hdot_at_bounce": float(1 - H[300]**2)}
# GR control (b): k = +1 radiation only: H^2 = C/a^4 - 1/a^2; at H = 0, a'' = -C/a^3 < 0 (turnaround, not a bounce)
C = 4.0; a_t = math.sqrt(C)
out["GR_closed_radiation"] = {"a_at_H0": a_t, "addot_at_H0": -C / a_t**3, "is_bounce": False,
                              "note": "matter obeying SEC gives only a maximum of a(t); a k=+1 bounce in GR needs rho+3p<0 but not rho+p<0"}
# GR control (c): k = +1, canonical scalar with constant potential V plus kinetic energy: rho+p = phidot^2 >= 0, bounce exists
def rhs(t, y):
    a, v, pd = y            # 8 pi G = 1; V = 3 (so that pure dS has ell = 1)
    V = 3.0
    rho_ = 0.5 * pd**2 + V; p_ = 0.5 * pd**2 - V
    return [v, -a * (rho_ + 3 * p_) / 6, -3 * (v / a) * pd]
pd0 = 0.3; a0 = math.sqrt(3 / (0.5 * pd0**2 + 3.0))     # H = 0 exactly at t = 0
s2 = solve_ivp(rhs, [0, 2], [a0, 0.0, pd0], rtol=1e-12, atol=1e-14, dense_output=True)
s3 = solve_ivp(rhs, [0, -2], [a0, 0.0, pd0], rtol=1e-12, atol=1e-14, dense_output=True)
out["GR_closed_scalar_bounce"] = {"a_bounce": a0, "a(+2)": float(s2.y[0, -1]), "a(-2)": float(s3.y[0, -1]),
                                  "rho_plus_p_at_bounce": pd0**2, "addot_at_bounce": -a0 * (0.5 * pd0**2 + 3 + 3 * (0.5 * pd0**2 - 3)) / 6,
                                  "is_bounce_with_NEC_satisfied": bool(s2.y[0, -1] > a0 and s3.y[0, -1] > a0)}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
