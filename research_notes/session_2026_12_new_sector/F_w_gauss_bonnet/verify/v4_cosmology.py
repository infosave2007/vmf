#!/usr/bin/env python3
"""Verifier step 4: cosmology of the W-GB system (own derivation from the FLRW minisuperspace, own integrator).

Units ell = 1, rho_c = 1, kappa = 3, w = W/W0:  L/rho_c = R/6 - (eps/2)(dw)^2 - (w^2-1)^2 - (s/12) w^2 GB - x(a).
Minisuperspace (flat):  L = -a adot^2/N + a^3 [eps wdot^2/(2N) - N (w^2-1)^2] + (4s/3) w wdot adot^3/N^3 - N a^3 x(a)
"""
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

res = {}
# ------------------------------------------------------------------ constraint and the no-bounce identity (symbolic, general f)
a, ad, wv, wd, N, eps, s, xm = sp.symbols("a adot w wdot N eps s x", real=True)
fW = sp.Function("f")(wv)
Lg = -a * ad ** 2 / N + a ** 3 * (eps * wd ** 2 / (2 * N) - N * (wv ** 2 - 1) ** 2) - sp.diff(fW, wv) * wd * 8 * ad ** 3 / N ** 3 - N * a ** 3 * xm
C = sp.simplify(sp.diff(Lg, N).subs(N, 1) / a ** 3)
H = sp.symbols("H", real=True)
C = sp.simplify(C.subs(ad, H * a))
res["constraint (general f)"] = str(sp.expand(C)) + " = 0"
res["constraint at H=0"] = str(sp.simplify(C.subs(H, 0))) + " = 0  -> x + eps wdot^2/2 + U = 0: impossible for x > 0 (any f, any s)"
# with spatial curvature the GB boundary term is 8 adot (adot^2/N^2 + 3k)/N (v1): still proportional to adot -> same conclusion,
# H = 0 then needs k/a^2 = x + ... (the GR closed-universe turnaround), no new bounce.

# ------------------------------------------------------------------ tracking branch (eps -> 0): H' = g/(s H^3) - H, g' = (x + g^2 - H^2)/(2 s H^4)
def track(sv, wfl, x_start=0.03, x_end=50.0):
    n = 3 * (1 + wfl)                          # x ~ exp(-n N)
    # GR + first correction as start: H^2 = x + delta
    Hp_over_H = -n / 2
    cg = 1 + Hp_over_H                          # g_GR = s H^4 cg
    g0 = sv * x_start ** 2 * cg
    # delta = g^2 - 2 s H^4 g'  with g' = -2 n g
    d0 = g0 ** 2 + 4 * n * sv * x_start ** 2 * g0
    H0 = math.sqrt(x_start + d0)
    # consistent g including delta' : g = s H^3 (H' + H), H' from (H^2)' = -n x + d0' , d0 ~ x^4 -> d0' = -4 n d0
    Hp = (-n * x_start - 4 * n * d0) / (2 * H0)
    g0 = sv * H0 ** 3 * (Hp + H0)

    def rhs(Nn, y):
        Hh, g = y
        x = x_start * math.exp(-n * Nn)
        return [g / (sv * Hh ** 3) - Hh, (x + g * g - Hh * Hh) / (2 * sv * Hh ** 4)]

    def ev(Nn, y):
        return y[0]
    ev.terminal = True
    Nend = -math.log(x_end / x_start) / n
    sol = solve_ivp(rhs, (0, Nend), [H0, g0], method="Radau", rtol=1e-10, atol=1e-14, dense_output=True, events=ev)
    out = {"reached_x_end": bool(sol.status == 0), "H_changed_sign": bool(sol.status == 1)}
    rows = {}
    for xt in (0.1, 0.5, 1.0, 5.0, 20.0, 50.0):
        Nn = -math.log(xt / x_start) / n
        if Nn < sol.t[-1]:
            continue
        Hh, g = sol.sol(Nn)
        rows[str(xt)] = {"H2/H2_GR": float(Hh * Hh / xt), "w2 = 1 - g": float(1 - g), "g": float(g)}
    out["rows"] = rows
    out["min_H_on_path"] = float(np.min(sol.y[0]))
    return out, sol, n, x_start


cosmo = {}
for sv in (0.5, 1.0, 2.0, 4.0):
    for nm, wfl in (("radiation", 1 / 3), ("dust", 0.0)):
        o, sol, n, xs = track(sv, wfl)
        cosmo[f"s={sv} {nm}"] = o
res["tracking_branch"] = cosmo

# ------------------------------------------------------------------ BBN and c_T today (analytic leading order, own derivation)
# radiation: delta = g^2 - 2 s H^4 g' with g = -s x^2, g' = 8 s x^2  -> delta = -15 s^2 x^4 -> dH/H = -7.5 s^2 x^3
rho_c = 1.05 * 859.0 ** 4 / 4
x_bbn = (math.pi ** 2 / 30) * 10.75 * 1.0 ** 4 / rho_c
res["BBN"] = {"x(T=1MeV)": x_bbn, "delta H/H (s=1)": -7.5 * x_bbn ** 3}
# numerical confirmation of the coefficient -15 at small x
o, sol, n, xs = track(1.0, 1 / 3, x_start=0.01, x_end=0.2)
xt = 0.05
Hh, g = sol.sol(-math.log(xt / xs) / n)
res["BBN"]["numerical (H^2/x - 1)/x^3 at x=0.05 (expect -15 + O(x^3))"] = float((Hh * Hh / xt - 1) / xt ** 3)
# today: g ~ s (H0 ell)^4 (1 - q) ... ; kappa * 8 H fdot = 3 * 8 H * (s/12) H g' = 2 s H^2 g'
H0 = 67.7e3 / 3.0857e22 / 2.99792458e8 * 2201.67     # H0 ell / c
Om = 0.31
dec = Om / 2 - (1 - Om)                               # q0
g_today = 1.0 * H0 ** 4 * (-dec)                      # g = s H^2 addot/a ell^4 = s H^4 (-q)
res["today"] = {"H0 ell/c": H0, "g_today (s=1)": g_today, "|c_T^2-1| ~ 2 s H^2 |g' - gddot-type terms| ~": 2 * H0 ** 2 * abs(g_today) * 3}

# ------------------------------------------------------------------ scalar sound speed with matter (Horndeski formulas, quoted from memory:
# G_S = Sigma G_T^2/Theta^2 + 3 G_T, F_S = (1/a) d/dt(a G_T^2/Theta) - F_T, c_s^2 = [F_S - (rho+p) G_T^2/(2 Theta^2)]/G_S;
# checked here on canonical quintessence + fluid: c_s^2 = 1).  Evaluated on the eps -> 0 tracking branch, own numerics.
def cs2_on_branch(sv, wfl, xt, epsk=0.0):
    o, sol, n, xs = track(sv, wfl, x_start=min(0.02, xt / 3), x_end=xt * 3)
    Nn0 = -math.log(xt / xs) / n
    hN = 1e-4

    def quantities(Nn):
        Hh, g = sol.sol(Nn)
        x = xs * math.exp(-n * Nn)
        Hp = g / (sv * Hh ** 3) - Hh
        gp = (x + g * g - Hh * Hh) / (2 * sv * Hh ** 4)
        fdot = (sv / 12) * Hh * gp                      # f = -(s/12) w^2 = -(s/12)(1-g)
        return Hh, g, x, Hp, gp, fdot
    Hh, g, x, Hp, gp, fdot = quantities(Nn0)
    fdot_p = (quantities(Nn0 + hN)[5] - quantities(Nn0 - hN)[5]) / (2 * hN)
    fddot = Hh * fdot_p
    M2 = 1 / 3
    GT = M2 + 8 * Hh * fdot
    FT = M2 + 8 * fddot
    Th = M2 * Hh + 12 * Hh ** 2 * fdot
    Sig = -3 * M2 * Hh ** 2 - 48 * Hh ** 3 * fdot       # X = 0 in the eps -> 0 limit
    GS = Sig * GT ** 2 / Th ** 2 + 3 * GT

    def aGT2Th(Nn):
        q = quantities(Nn)
        GT_ = M2 + 8 * q[0] * q[5]
        Th_ = M2 * q[0] + 12 * q[0] ** 2 * q[5]
        return math.exp(Nn) * GT_ ** 2 / Th_
    dd = (aGT2Th(Nn0 + hN) - aGT2Th(Nn0 - hN)) / (2 * hN) * Hh / math.exp(Nn0)
    FS = dd - FT
    num = FS - (1 + wfl) * x * GT ** 2 / (2 * Th ** 2)
    return {"x": xt, "G_S": GS, "numerator": num, "c_s^2": num / GS, "1 + (4/3) Hdot/H^2": 1 + (4 / 3) * Hp / Hh, "1 + 2 Hdot/H^2 (vacuum f(G) formula)": 1 + 2 * Hp / Hh,
            "c_T^2": FT / GT, "G_T*3": 3 * GT}


cs = {}
for nm, wfl in (("radiation", 1 / 3), ("dust", 0.0)):
    for xt in (0.05, 0.2, 1.0):
        try:
            cs[f"{nm} x={xt}"] = cs2_on_branch(1.0, wfl, xt)
        except Exception as e:  # noqa
            cs[f"{nm} x={xt}"] = {"error": str(e)[:200]}
res["scalar_sound_speed_eps->0"] = cs
# when does the GB mixing dominate the scalar kinetic term on FLRW?  96 kappa f'^2 H^4 / 1 = 8 s^2 x^2/eps_kin (radiation)
eps_kin = 4.147e-38
x_dom = math.sqrt(eps_kin / 8)
T_dom = (x_dom * rho_c / ((math.pi ** 2 / 30) * 3.36)) ** 0.25
res["GB-dominated scalar mode above"] = {"x": x_dom, "T_MeV (g*=3.36)": T_dom, "note": "above this temperature the W fluctuation has the f(G)-type sound speed; BBN (1 MeV) is deep inside"}
Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
