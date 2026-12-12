"""Verifier, A6: net e-folds per cycle in the repo's closed-FLRW bounce (Task K background).
Nothing is imported from the checker or from the repo.  Units ell = 1, rho_c = 1.

Route differs from the checker's (closed-form roots in mpmath + ODE with H^2 = F(a) hard-wired):
 P1. Free evolution of THREE variables (N = ln a, H, L = ln x) with the homogeneous limit of the Task K equations as
     printed in k_lib.py lines 10-13 (b_t = H, lnu_t = -3 H (1+w_eff), H_t = s - (3/2) eps^2 (x+y) - H^2); the Friedmann
     constraint H^2 = x/(1+x) - 1/a^2 is NOT used in the evolution, only monitored.  x is an independent variable,
     so nothing forces x = C/a^4.
 P2. The same system with bulk viscosity (entropy production in every lap, Tolman's mechanism), integrated dynamically.
     Question: does the bounce radius move, i.e. is a net Delta N bounce-to-bounce possible with ANY entropy production?
 P3. Analytic bound valid for any matter: at any bounce a_b^2 = (1+x_b)/x_b, hence 1 < a_b <= sqrt(2) for x_b >= 1.
 P4. Gauss-Chebyshev quadrature in u = a^2 (roots u1 u2 = C, u1 + u2 = C): e-folds, proper time and CONFORMAL time of
     half a cycle.  Conformal time tells whether light crosses the 3-sphere, i.e. whether 'beyond the horizon' exists.
 P5. Number of Hubble volumes in the 3-sphere at x = 1 (end of the saturated phase).
 P6. Same question for the flat cuscuton law of RING_OF_UNIVERSES_RU.md line 12 with closed curvature added.
 P7. Number of past laps in the closed model when entropy grows by (1+delta) per lap (pinned bounce radius).
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from mpmath import mp, mpf, quad as mquad, sqrt as msqrt, log as mlog, pi as mpi, cos as mcos, nstr

out = {}
W = 1.0 / 3.0

# ------------------------------------------------------------------ P1, P2
def rhs(t, Y, z0):
    N, H, L = Y
    x = math.exp(L)
    y = W * x - 3.0 * z0 * H * x          # bulk viscous pressure, zeta = z0 * x  (z0 = 0: perfect fluid)
    eps = 1.0 / (1.0 + x)
    s = x * eps
    return [H, s - 1.5 * eps * eps * (x + y) - H * H, -3.0 * H * (1.0 + y / x)]

def run(xb, z0, nb, tmax):
    ab = math.sqrt((1 + xb) / xb)
    Y0 = [math.log(ab), 0.0, math.log(xb)]
    ev = lambda t, Y, z0: Y[1]
    sol = solve_ivp(rhs, [0, tmax], Y0, method="DOP853", rtol=1e-13, atol=1e-15, events=ev, args=(z0,), max_step=tmax / 2000)
    rec = [{"kind": "bounce", "t": 0.0, "ln_a": Y0[0], "x": xb, "constraint": 0.0}]
    for t, Y in zip(sol.t_events[0], sol.y_events[0]):
        if t < 1e-9:
            continue
        a, x = math.exp(Y[0]), math.exp(Y[2])
        kind = "bounce" if x > 1 else "maximum"
        rec.append({"kind": kind, "t": float(t), "ln_a": float(Y[0]), "x": float(x),
                    "constraint": float(Y[1] ** 2 - x / (1 + x) + 1 / a ** 2)})
    b = [r for r in rec if r["kind"] == "bounce"][: nb + 1]
    m = [r for r in rec if r["kind"] == "maximum"][:nb]
    res = {"x_b0": xb, "z0_viscosity": z0,
           "ln_a_at_bounces": [r["ln_a"] for r in b],
           "x_at_bounces": [r["x"] for r in b],
           "ln_a_at_maxima": [r["ln_a"] for r in m],
           "net_dN_bounce_to_bounce": [b[i + 1]["ln_a"] - b[i]["ln_a"] for i in range(len(b) - 1)],
           "check a_b^2 x_b/(1+x_b) - 1": [math.exp(2 * r["ln_a"]) * r["x"] / (1 + r["x"]) - 1 for r in b],
           "entropy_ratio_per_lap (x a^4)^(3/4)": [((b[i + 1]["x"] * math.exp(4 * b[i + 1]["ln_a"])) /
                                                   (b[i]["x"] * math.exp(4 * b[i]["ln_a"]))) ** 0.75 for i in range(len(b) - 1)],
           "growth_of_ln_a_max_per_lap": [m[i + 1]["ln_a"] - m[i]["ln_a"] for i in range(len(m) - 1)],
           "expansion_efolds": [m[i]["ln_a"] - b[i]["ln_a"] for i in range(len(m))],
           "contraction_efolds": [m[i]["ln_a"] - b[i + 1]["ln_a"] for i in range(min(len(m), len(b) - 1))],
           "max_abs_constraint_at_events": max(abs(r["constraint"]) for r in rec)}
    return res

runs = []
for xb, tmax in [(10.0, 60.0), (100.0, 150.0), (1.0e4, 1300.0)]:
    runs.append(run(xb, 0.0, 3, tmax))
out["P1_perfect_fluid_free_evolution"] = runs
visc = []
for xb, z0, tmax in [(10.0, 0.02, 400.0), (100.0, 0.02, 1500.0), (100.0, 0.05, 6000.0)]:
    visc.append(run(xb, z0, 4, tmax))
out["P2_bulk_viscosity_free_evolution"] = visc

# ------------------------------------------------------------------ P3
# H = 0 gives a^2 = (1+x)/x for any matter.  It is a minimum (bounce) iff dH/dt > 0 there:
#   dH/dt = 1/a^2 - (3/2)(x+y)/(1+x)^2 = [x (1+x) - (3/2)(1+w) x]/(1+x)^2 > 0  <=>  x_b > (1+3w)/2   (w = y/x at the bounce)
import sympy as sp
_x, _w = sp.symbols("x w", positive=True)
_Hdot = (1 / ((1 + _x) / _x) - sp.Rational(3, 2) * (_x + _w * _x) / (1 + _x) ** 2)
_cond = sp.simplify(_Hdot * (1 + _x) ** 2 / _x)            # = x - (1+3w)/2
out["P3_bound"] = {
    "statement": "H = 0 with x > 0 gives a^2 = (1+x)/x for any equation of state and any entropy production; it is a bounce iff "
                 "x_b > (1+3w_b)/2. Radiation: x_b > 1, so 1 < a_b < sqrt(2). Any matter with w_b >= 0: x_b > 1/2, a_b < sqrt(3). "
                 "Hence the sum of ALL net e-folds bounce-to-bounce over any number of laps is bounded.",
    "sympy: (dH/dt)(1+x)^2/x at H=0": str(_cond),
    "bound_radiation ln(2)/2": math.log(2) / 2,
    "bound_w>=0 ln(3)/2": math.log(3) / 2,
    "escape": "for -1/3 < w_b < 0 the bound weakens to a_b^2 < 1 + 2/(1+3 w_b); for w_b <= -1/3 at the turning point there is no "
              "bound (closed de Sitter type bounce at low density). That is a different bounce mechanism, not in the repo model",
    "for x_b >= 1.37e45: a_b - 1 <": 0.5 / 1.37e45,
    "largest possible |net dN| between two bounces with x_b >= 1.37e45": 0.5 * math.log1p(1 / 1.37e45)}

# ------------------------------------------------------------------ P4
mp.dps = 60
def half_cycle(xb):
    xb = mpf(xb)
    u1 = (1 + xb) / xb
    u2 = 1 + xb
    C = u1 * u2
    mid, half = (u1 + u2) / 2, (u2 - u1) / 2
    # u = mid - half cos(theta); du / sqrt((u-u1)(u2-u)) = dtheta ; H^2 = (u-u1)(u2-u) / (u (u^2 + C))
    uf = lambda th: mid - half * mcos(th)
    f_eta = lambda th: msqrt(uf(th) ** 2 + C) / (2 * uf(th))                  # d eta = da/(a^2 H)
    f_t = lambda th: msqrt(uf(th) ** 2 + C) / (2 * msqrt(uf(th)))             # dt = da/(a H)
    f_N = lambda th: half * mp.sin(th) / (2 * uf(th))                          # dN = du/(2u)
    # break points: the integrand is peaked at theta ~ 2/sqrt(C)
    th0 = 2 / msqrt(C)
    pts = [mpf(0)] + [th0 * mpf(10) ** k for k in range(-2, 60) if th0 * mpf(10) ** k < 1] + [mpf(1), mpi]
    eta = mquad(f_eta, pts)
    N = mquad(f_N, pts)
    T = mquad(f_t, pts)
    return {"x_b": nstr(xb, 6), "N_exp_quadrature": nstr(N, 14), "half_ln_xb": nstr(mlog(xb) / 2, 14),
            "conformal_time_half_cycle": nstr(eta, 12), "over_pi": nstr(eta / mpi, 12),
            "proper_time_half_cycle_in_ell_over_c": nstr(T, 10)}
out["P4_half_cycle_quadrature"] = [half_cycle(x) for x in ["10", "1e2", "1e4", "1e8", "1e12", "1.37e45", "3.43e46", "5.49e47"]]
out["P4_note"] = ("Conformal time of half a cycle tends to pi from below (full cycle: 2 pi): a light front reaches the antipode in about half a cycle. "
                  "Nothing stays beyond the PARTICLE horizon for more than one cycle. At a given instant there are "
                  "many Hubble volumes (P5), so 'no beyond the horizon' is true only in the particle-horizon sense.")

# ------------------------------------------------------------------ P5
p5 = []
for xb in (1.37e45, 3.43e46, 5.49e47):
    C = (1 + xb) ** 2 / xb
    a1 = C ** 0.25                         # x = 1
    H2 = 0.5 - 1 / a1 ** 2
    RH = 1 / math.sqrt(H2)
    p5.append({"x_b": xb, "a(x=1)/ell": a1, "Hubble_radius/ell": RH,
               "Hubble_volumes_in_3-sphere_at_x=1": 2 * math.pi ** 2 * a1 ** 3 / (4 * math.pi / 3 * RH ** 3),
               "a_max_m (ell = 2201.7 m)": 2201.7 * math.sqrt(1 + xb),
               "3-sphere volume at bounce, km^3": 2 * math.pi ** 2 * 2.2017 ** 3})
out["P5_hubble_volumes"] = p5

# ------------------------------------------------------------------ P6
# RING doc line 12: H^2 = rho (1 - rho/rho_c)/(3 M^2); in units rho_c = 1, ell_c^2 = 3 M^2/rho_c = 1: H^2 = x (1 - x).
# flat, conserved fluid: H = 0 only at x = 1 (bounce) and x = 0 (never reached): no turnaround, no second bounce.
# closed: H^2 = x(1-x) - 1/a^2, x = C/a^4 -> free evolution again, 3 variables.
def rhs_c(t, Y):
    N, H, L = Y
    x = math.exp(L)
    # d/dt of H^2 = x(1-x) - e^{-2N}:  2 H H' = (1-2x) x' + 2 H e^{-2N}, x' = -4 H x
    return [H, -2.0 * x * (1 - 2 * x) + math.exp(-2 * N), -4.0 * H]
def run_c(C):
    # bounce: largest-density root of C/a^4 (1 - C/a^4) = 1/a^2  ->  a^6 - C a^4 + C^2 = 0 in a^2: v^3 - C v^2 + C^2 = 0
    roots = np.roots([1.0, -C, 0.0, C * C])
    v = sorted(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    vb, vm = v[0], v[1]
    Y0 = [0.5 * math.log(vb), 0.0, math.log(C / vb ** 2)]
    sol = solve_ivp(rhs_c, [0, 40 * math.sqrt(C)], Y0, method="DOP853", rtol=1e-13, atol=1e-15, events=lambda t, Y: Y[1])
    ev = [(float(t), float(Y[0])) for t, Y in zip(sol.t_events[0], sol.y_events[0]) if t > 1e-9][:6]
    mins = [e[1] for i, e in enumerate(ev) if i % 2 == 1]
    return {"C": C, "a_b": math.sqrt(vb), "a_max": math.sqrt(vm), "x_b": C / vb ** 2,
            "net_dN_bounce_to_bounce": [mins[0] - Y0[0]] + [mins[i + 1] - mins[i] for i in range(len(mins) - 1)]}
out["P6_cuscuton_law_closed"] = [run_c(30.0), run_c(1000.0)]
out["P6_note"] = ("Flat cuscuton law with a conserved fluid has no turnaround at low density (H = 0 only at x = 1), so there is no "
                  "second lap at all (repo row 7). With closed curvature it cycles and net dN = 0 again.")

# ------------------------------------------------------------------ P7
p7 = []
for xb in (1.37e45, 5.49e47):
    C = (1 + xb) ** 2 / xb
    for delta in (6e-3, 1e-3, 7.8e14):
        # S ~ C^(3/4); cycles exist only for C >= 4 (discriminant C^2 - 4C >= 0)
        p7.append({"x_b_now": xb, "delta": delta, "past_laps_until_C=4": math.log(C / 4) / ((4 / 3) * math.log1p(delta))})
out["P7_past_laps_closed_model"] = p7
json.dump(out, open("v3_closed_bounce.json", "w"), indent=1)
print(json.dumps(out, indent=1))
