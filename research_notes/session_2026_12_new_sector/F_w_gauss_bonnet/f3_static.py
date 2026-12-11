#!/usr/bin/env python3
"""F_w_gauss_bonnet step 3 (C2, C3): static spherically symmetric Einstein-W-GB equations in the limit eps_kin -> 0
(W algebraic; equivalent to R/(2 kappa) + F(GB)), exterior correction to Schwarzschild, interior integration.

Units: ell = 1, rho_c = 1, kappa = 3.  ds^2 = -A dt^2 + dr^2/B + r^2 dOmega^2, nu' = A'/(2A), q = w^2.
kappa L_red = a b + a/b + 2 r a'/b - 3 a b r^2 (q-1)^2 + 2 s q' a' (1/b^2 - 1)/b      (a = sqrt A, b = 1/sqrt B)
(derived in f1_symbolic: sqrt(-g) GB = d/dr[8 a'(1/b^2-1)/b], kappa f = -(s/4) q).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

OUT = Path(__file__).with_suffix(".json")
res: dict = {}

# ----------------------------------------------------------------------------- equations from the reduced Lagrangian
r, s = sp.symbols("r s", positive=True)
a = sp.Function("a")(r)
b = sp.Function("b")(r)
q = sp.Function("q")(r)
L = a * b + a / b + 2 * r * a.diff(r) / b - 3 * a * b * r ** 2 * (q - 1) ** 2 + 2 * s * q.diff(r) * a.diff(r) * (1 / b ** 2 - 1) / b


def EL(Lag, fn):
    return sp.diff(Lag, fn) - sp.diff(sp.diff(Lag, fn.diff(r)), r)


Ea, Eb, Eq = EL(L, a), sp.diff(L, b), EL(L, q)
B, nu1, nu2, B1, q0, q1, q2 = sp.symbols("B nu1 nu2 B1 q q1 q2", real=True)
# substitute a = exp(nu), b = B^(-1/2)
nuf = sp.Function("nu")(r)
Bf = sp.Function("Bf")(r)
sub_fn = {a: sp.exp(nuf), b: Bf ** sp.Rational(-1, 2)}


def to_syms(e):
    e = e.subs(sub_fn).doit()
    e = e.subs({nuf.diff(r, 2): nu2, Bf.diff(r, 2): sp.Symbol("B2"), q.diff(r, 2): q2})
    e = e.subs({nuf.diff(r): nu1, Bf.diff(r): B1, q.diff(r): q1})
    e = e.subs({Bf: B, q: q0})
    return sp.simplify(e / sp.exp(nuf))


eb = sp.simplify(to_syms(Eb))                 # constraint: gives nu1
ea = sp.simplify(to_syms(Ea) * sp.sqrt(B))    # gives B1 (contains q2)
eq = sp.simplify(to_syms(Eq) * sp.sqrt(B))    # gives q (contains nu2, B1)
nu1_sol = sp.simplify(sp.solve(eb, nu1)[0])
B1_sol = sp.simplify(sp.solve(ea, B1)[0])
res["nu1"] = str(nu1_sol)
res["B1"] = str(B1_sol)
res["q_equation"] = str(sp.simplify(eq))
Dden = r - s * q1 * (1 - 3 * B)
chk1 = sp.simplify(nu1_sol - (1 - B - 3 * r ** 2 * (q0 - 1) ** 2) / (2 * B * Dden))
chk2 = sp.simplify(B1_sol - (1 - B - 3 * r ** 2 * (q0 - 1) ** 2 - 2 * s * q2 * B * (B - 1)) / Dden)
res["hand_derivation_checks_(should_be_0)"] = [str(chk1), str(chk2)]
# Schwarzschild check of the q equation: q = 1 - 2 s M^2/r^6
Ms = sp.symbols("M", positive=True)
Bs = 1 - 2 * Ms / r
chk3 = sp.simplify(eq.subs({nu2: sp.diff(sp.log(Bs) / 2, r, 2), nu1: sp.diff(sp.log(Bs) / 2, r), B1: sp.diff(Bs, r), B: Bs, q0: 1 - 2 * s * Ms ** 2 / r ** 6}))
res["q_equation_on_Schwarzschild_with_q=1-2sM^2/r^6_(should_be_0)"] = str(chk3)

# solve for q2: nu2 = d/dr nu1_sol (chain rule with B1_sol)
nu2_expr = sp.diff(nu1_sol, r) + sp.diff(nu1_sol, B) * B1_sol + sp.diff(nu1_sol, q0) * q1 + sp.diff(nu1_sol, q1) * q2
eq_full = eq.subs({nu2: nu2_expr}).subs({nu1: nu1_sol, B1: B1_sol})
eq_num = sp.numer(sp.together(eq_full))
co = sp.Poly(sp.expand(eq_num), q2)
res["degree_of_q_equation_in_q''"] = co.degree()
if co.degree() == 1:
    q2_sol = sp.simplify(-co.all_coeffs()[1] / co.all_coeffs()[0])
    lead = sp.factor(co.all_coeffs()[0])
    res["coefficient_of_q''_(singular_where_0)"] = str(lead)
else:
    raise SystemExit("q'' equation not linear")
f_q2 = sp.lambdify((r, B, q0, q1, s), q2_sol, "numpy")
f_B1 = sp.lambdify((r, B, q0, q1, q2, s), B1_sol, "numpy")
f_nu1 = sp.lambdify((r, B, q0, q1, s), nu1_sol, "numpy")
f_lead = sp.lambdify((r, B, q0, q1, s), lead, "numpy")

# linearised homogeneous mode about tracking in the far field (B -> 1): delta q'' = -delta q/(s^2 u^2)
dq, dq2 = sp.symbols("dq dq2")
lin = sp.series(sp.simplify(eq_num.subs({q0: 1 - 2 * s * Ms ** 2 / r ** 6 + dq, q1: 12 * s * Ms ** 2 / r ** 7, q2: -84 * s * Ms ** 2 / r ** 8 + dq2, B: Bs})), dq, 0, 2).removeO()
c_dq = sp.diff(lin, dq).subs({dq: 0, dq2: 0})
c_dq2 = sp.diff(eq_num.subs({q0: 1 - 2 * s * Ms ** 2 / r ** 6, q1: 12 * s * Ms ** 2 / r ** 7, q2: dq2, B: Bs}), dq2)
k2_static = sp.simplify(c_dq / c_dq2)  # delta q'' = -k2 delta q  (WKB, ignoring delta q')
k2_far = sp.simplify(sp.limit(k2_static * (2 * Ms / r ** 3) ** 2 * s ** 2, r, sp.oo))
res["static_mode_k^2 * s^2 u^2 (far field, expect +1 = oscillatory static ripples, wrong-sign gradient)"] = str(k2_far)
u_s = sp.symbols("u", positive=True)
k2_deep = sp.simplify(sp.limit((k2_static * (2 * Ms / r ** 3) ** 2 * s ** 2).subs(Ms, u_s * r ** 3 / 2), r, 0))
res["static_mode_k^2 * s^2 u^2 at fixed u, r -> 0 (deep interior, B ~ -2M/r)"] = str(sp.simplify(k2_deep))

# ----------------------------------------------------------------------------- first-order exterior correction
# q0 = 1 - 2 s M^2/r^6 on Schwarzschild; B = 1 - 2M/r + dB, nu' = nu'_Schw + dnu1
qS = 1 - 2 * s * Ms ** 2 / r ** 6
src = (1 - B - 3 * r ** 2 * (qS - 1) ** 2 - 2 * s * sp.diff(qS, r, 2) * B * (B - 1)) / (r - s * sp.diff(qS, r) * (1 - 3 * B))
eps = sp.symbols("eps")  # bookkeeping
dBf = sp.Function("dB")(r)
# linearise B' = src(B) around Schwarzschild to first order in s^2
rhs0 = src.subs(B, Bs)
lin_rhs = sp.series(rhs0.subs(s, eps * s), eps, 0, 3).removeO()
order2 = sp.simplify(lin_rhs.coeff(eps, 2))  # source at O(s^2); O(s^1) must vanish
res["O(s) source vanishes"] = bool(sp.simplify(lin_rhs.coeff(eps, 1)) == 0)
# (r dB)' = r * order2  (the homogeneous part of d(src)/dB at s=0 is -1/r)
dB_sol = sp.simplify(sp.integrate(sp.expand(r * order2), r) / r)
dB_sol = sp.simplify(dB_sol - sp.limit(dB_sol * r, r, sp.oo) / r)  # keep ADM mass M
res["delta_B_O(s^2)"] = str(sp.factor(dB_sol))
# nu' correction
nu1_full = (1 - B - 3 * r ** 2 * (qS - 1) ** 2) / (2 * B * (r - s * sp.diff(qS, r) * (1 - 3 * B)))
nu1_ser = sp.series(nu1_full.subs({B: Bs + dB_sol}).subs(s, eps * s), eps, 0, 3).removeO()  # dB_sol ~ s^2 carries eps^2
dnu1 = sp.simplify(nu1_ser.coeff(eps, 2))
dnu = sp.simplify(sp.integrate(sp.expand(sp.apart(dnu1, r)), r))
dnu = sp.simplify(dnu - sp.limit(dnu, r, sp.oo))
res["delta_nu_O(s^2)"] = str(sp.factor(dnu))
dA_over_A = sp.simplify(2 * dnu)
res["delta_A/A_O(s^2)"] = str(sp.factor(dA_over_A))
# in terms of u = 2M/r^3 (ell = 1) and x = 2M/r
xs = sp.symbols("x", positive=True)
res["delta_A/A_in_u_x"] = str(sp.factor(sp.simplify(dA_over_A.subs(Ms, u_s * r ** 3 / 2).subs(r, (xs / u_s) ** sp.Rational(1, 2)))))
res["delta_B_in_u_x"] = str(sp.factor(sp.simplify(dB_sol.subs(Ms, u_s * r ** 3 / 2).subs(r, (xs / u_s) ** sp.Rational(1, 2)))))
# S(x) = (dA/A)/(s^2 u^3) and its small-x series (the closed form cancels catastrophically for x << 1)
S_x = sp.simplify(dA_over_A.subs(Ms, u_s * r ** 3 / 2).subs(r, (xs / u_s) ** sp.Rational(1, 2)) / (s ** 2 * u_s ** 3))
S_ser = sp.series(S_x, xs, 0, 4).removeO()
res["delta_A/A = s^2 u^3 S(x), S(x) small-x series"] = str(S_ser)
res["delta_B = s^2 u^3 (72 - 67 x)/12"] = True
f_dB = sp.lambdify((r, Ms, s), dB_sol, "numpy")
f_S = sp.lambdify(xs, S_x, "mpmath")
f_Sser = sp.lambdify(xs, S_ser, "numpy")
import mpmath as mp
mp.mp.dps = 60


def dA_num(xv, uv, sv=1.0):
    Sv = float(f_Sser(xv)) if xv < 1e-2 else float(f_S(mp.mpf(xv)))
    return sv ** 2 * uv ** 3 * Sv


G, C, MSUN = 6.67430e-11, 2.99792458e8, 1.98847e30
ELL = 2201.6727557685685


def M_geo(M_kg):  # GM/c^2 in units of ell
    return G * M_kg / C ** 2 / ELL


ext = {}
for name, Mk, rm in (("Earth surface", 5.9722e24, 6.371e6), ("GP-B orbit", 5.9722e24, 7.013e6), ("LAGEOS-II orbit", 5.9722e24, 12.163e6),
                     ("Sun surface (Cassini limb)", MSUN, 6.957e8), ("Mercury orbit", MSUN, 5.79e10),
                     ("neutron star surface 1.4 Msun, 12 km", 1.4 * MSUN, 12e3),
                     ("3 Msun light ring", 3 * MSUN, "lr"), ("10 Msun light ring", 10 * MSUN, "lr"), ("62 Msun light ring", 62 * MSUN, "lr")):
    Mg = M_geo(Mk)
    rr = 3 * Mg if rm == "lr" else rm / ELL
    xv, uv = 2 * Mg / rr, 2 * Mg / rr ** 3
    dA = dA_num(xv, uv)
    dBv = uv ** 3 * (72 - 67 * xv) / 12
    ext[name] = {"x = r_s/r": xv, "u": uv, "dA/A (s=1)": dA, "dB (s=1)": dBv,
                 "dA/A relative to the Newtonian potential x": dA / xv, "dB relative to x": dBv / xv}
for nm, Msun_ in (("3 Msun", 3.0), ("10 Msun", 10.0), ("62 Msun", 62.0), ("1e6 Msun", 1e6)):
    uh = (1 / (2 * M_geo(Msun_ * MSUN))) ** 2
    ext[nm + " horizon"] = {"u_h": uh, "horizon shift delta r_h/r_h (s=1) = -(5/12) u_h^3": -5 * uh ** 3 / 12}
res["exterior_corrections"] = ext
res["exterior_scaling"] = "delta A/A = s^2 u^3 S(x), delta B = s^2 u^3 (72 - 67x)/12, x = r_s/r; multiply the s = 1 numbers by s^2"

# ----------------------------------------------------------------------------- interior integration (formal tracking branch)
def integrate_inward(Mg, sv, u0, pert_order=1, kick=0.0, rmin_frac=1e-3, rtol=1e-10):
    """start at u = u0 on Schwarzschild + O(s^2) correction with tracking q; integrate inward to the melt q = 0 or a singular point."""
    r0 = (2 * Mg / u0) ** (1 / 3)
    B0 = 1 - 2 * Mg / r0 + (float(f_dB(r0, Mg, sv)) if pert_order else 0.0)
    q_tr = lambda rr: 1 - 2 * sv * Mg ** 2 / rr ** 6
    q00 = q_tr(r0) * (1 + kick)
    q10 = 12 * sv * Mg ** 2 / r0 ** 7

    def rhs(rr, y):
        Bv, qv, q1v = y
        q2v = f_q2(rr, Bv, qv, q1v, sv)
        return [f_B1(rr, Bv, qv, q1v, q2v, sv), q1v, q2v]

    def melt(rr, y):
        return y[1]
    melt.terminal = True

    def sing(rr, y):
        return abs(rr - sv * y[2] * (1 - 3 * y[0])) / rr - 1e-4
    sing.terminal = True

    def lead0(rr, y):
        return f_lead(rr, y[0], y[1], y[2], sv)
    lead0.terminal = True

    def big(rr, y):
        return abs(y[1]) - 5.0
    big.terminal = True

    sol = solve_ivp(rhs, (r0, r0 * rmin_frac), [B0, q00, q10], method="Radau", rtol=rtol, atol=1e-13, events=[melt, sing, lead0, big], dense_output=True, max_step=r0 / 200)
    rE = float(sol.t[-1])
    Bv, qv, q1v = [float(v) for v in sol.y[:, -1]]
    why = "end of range"
    for i, nm in enumerate(("melt q=0", "D=0 singular point", "coefficient of q''=0", "|q|>5 runaway")):
        if sol.t_events[i].size:
            why = nm
    uE = 2 * Mg / rE ** 3
    out = {"M_over_ell": Mg, "s": sv, "u_start": u0, "r_start": r0, "stop": why, "r_stop": rE, "r_stop_km": rE * ELL / 1e3, "u_stop": uE,
           "B_stop": Bv, "q_stop": qv, "q1_stop": q1v, "solver_status": int(sol.status), "kick": kick,
           "B_stop_over_Schwarzschild": Bv / (1 - 2 * Mg / rE),
           "q_stop_minus_decoupling_tracking": qv - q_tr(rE),
           "D_over_r_stop": (rE - sv * q1v * (1 - 3 * Bv)) / rE}
    # sample the deviation from decoupling tracking
    rs_ = np.linspace(r0, rE, 9)
    out["samples_u_q_qtrack_B/BS"] = [[float(2 * Mg / x ** 3), float(sol.sol(x)[1]), float(q_tr(x)), float(sol.sol(x)[0] / (1 - 2 * Mg / x))] for x in rs_]
    if why == "melt q=0":
        # junction: continuity of p_a = 2 r sqrt(B) + 2 s q'(B-1) sqrt(B)  ->  sqrt|B+| = sqrt|B-| |1 + s q'(B- - 1)/r|
        fac = 1 + sv * q1v * (Bv - 1) / rE
        Bp = Bv * fac ** 2
        Mres = rE * (1 - Bp - rE ** 2) / 2
        out["junction"] = {"factor": fac, "B_plus": Bp, "M_residual_over_M": Mres / Mg, "m_MS_minus_over_M": rE * (1 - Bv) / 2 / Mg,
                           "vacuum_mass_inside_over_M": rE ** 3 / 2 / Mg,
                           "Kretschmann_centre": "48 M'^2/r^6 + 24/ell^4 -> infinity unless M' = 0"}
    return out


interior = {}
for label, Msun_ in (("3 Msun", 3.0), ("10 Msun", 10.0), ("1e6 Msun", 1e6)):
    Mg = M_geo(Msun_ * MSUN)
    for sv in (0.5, 1.0, 2.0, 4.0):
        runs = []
        u_h = (1 / (2 * Mg)) ** 2
        for u0 in ((0.03, 0.06, 0.12) if u_h < 0.02 else (1.3 * u_h, 0.12, 0.2)):
            try:
                runs.append(integrate_inward(Mg, sv, u0))
            except Exception as ex:  # noqa: BLE001
                runs.append({"u_start": u0, "error": repr(ex)})
        interior[f"{label}, s={sv}"] = runs
res["interior_runs"] = interior
# sensitivity: a 1e-9 relative kick of q at the start
Mg = M_geo(10 * MSUN)
res["interior_sensitivity_10Msun_s=1"] = [integrate_inward(Mg, 1.0, 0.06, kick=k) for k in (0.0, 1e-9, -1e-9, 1e-6, -1e-6)]

# decoupling-limit reference numbers
dec = {}
for label, Msun_ in (("3 Msun", 3.0), ("10 Msun", 10.0), ("1e6 Msun", 1e6)):
    Mg = M_geo(Msun_ * MSUN)
    row = {"r_s_km": 2 * Mg * ELL / 1e3, "u_horizon": (1 / (2 * Mg)) ** 2}
    for sv in (0.5, 1.0, 2.0, 4.0):
        um = math.sqrt(2 / sv)
        rm = (2 * Mg / um) ** (1 / 3)
        u_D0 = (1 / (9 * sv ** 2)) ** (1 / 3)
        row[f"s={sv}"] = {"u_melt": um, "r_melt_km": rm * ELL / 1e3, "r_melt_over_r_s": rm / (2 * Mg), "melt_inside_horizon": rm < 2 * Mg,
                          "M_residual_over_M_naive (no kink, no backreaction)": 1 - math.sqrt(sv / 2),
                          "u_where_D=0_deep_interior_estimate": u_D0, "r_D0_km": (2 * Mg / u_D0) ** (1 / 3) * ELL / 1e3,
                          "D=0_before_melt": u_D0 < um}
    dec[label] = row
res["decoupling_limit"] = dec
res["minimum_mass_for_melt_inside_horizon_Msun"] = {f"s={sv}": 0.5 * (sv / 2) ** 0.25 * ELL * C ** 2 / G / MSUN for sv in (0.5, 1.0, 2.0, 4.0)}
res["Hayward_reference"] = {"M_crit_Msun": 3 * math.sqrt(3) / 4 * ELL * C ** 2 / G / MSUN, "core": "de Sitter, regular, F = 1/(1+u)"}

OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if k not in ("interior_runs",)}, indent=1, default=float)[:6000])
for k, v in interior.items():
    for run_ in v:
        print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in run_.items() if a in ("u_start", "stop", "u_stop", "r_stop_km", "q_stop", "B_stop_over_Schwarzschild", "D_over_r_stop", "junction", "error")})
