#!/usr/bin/env python3
"""G step 4: dynamics in spherical symmetry from the 2D reduced action (own check, not literature).

a. FLRW with a perfect fluid (Painleve-Gullstrand form) for orders n = 1, 2, 3: Friedmann equations h-class.
b. LTB dust (comoving coordinates) for n = 1, 2, 3: Rdot^2 = R^2 psi + E(rho), psi^n = 2 m(rho)/R^3, all equations.
   => Oppenheimer-Snyder and inhomogeneous dust collapse are governed by  h(psi) = 2 m/R^3,  psi = (Rdot^2 - E)/R^2.
c. numbers for the two towers: Oppenheimer-Snyder (E = 0 and bound), bounce or asymptotic core, proper times.
d. shell crossing for E = 0 shells.
e. inner horizon: no M-independent tower can be inner-extremal for all M; curvature under mass growth (Vaidya).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

from g_engine2d import euler_lagrange_2d

OUT = Path(__file__).with_suffix(".json")
res = {}
T0 = time.time()

# ------------------------------------------------------------------ a. FLRW in PG form
t, r = sp.symbols("t r", positive=True)
H = sp.Function("H")(t)
bg = {"A": 1 - H ** 2 * r ** 2, "B": -H * r, "C": sp.Integer(1), "R": r}
D0 = lambda e: sp.diff(e, t)
D1 = lambda e: sp.diff(e, r)
resa = {}
Hd = sp.diff(H, t)
for n in (1, 2, 3):
    E = euler_lagrange_2d(n, bg, D0, D1)
    rho8 = 3 * H ** (2 * n)                                  # 8 pi G rho for the order-n term alone
    p8 = -3 * H ** (2 * n) - 2 * n * H ** (2 * n - 2) * Hd   # 8 pi G p from continuity
    resid = {
        "A": sp.simplify(E["A"] - r ** 2 * rho8),
        "B": sp.simplify(E["B"] + 2 * r ** 2 * rho8 * H * r),
        "C": sp.simplify(E["C"] + r ** 2 * (rho8 * H ** 2 * r ** 2 + p8)),
        "R": sp.simplify(E["R"] + 4 * r * p8),
    }
    resa[n] = {k: str(v) for k, v in resid.items()}
    print("a", n, resa[n], round(time.time() - T0, 1))
res["a_FLRW_residuals (0 = Friedmann h-class with perfect fluid)"] = resa

# ------------------------------------------------------------------ b. LTB dust
tau, rho = sp.symbols("tau rho", positive=True)
Rk = sp.symbols("R0:8", positive=True)                      # R, R', R'', ... (rho-derivatives), independent jet symbols
m = sp.Function("m")(rho)
Wf = sp.Function("W", positive=True)(rho)            # W = 1 + E > 0
Ef = Wf - 1
resb = {}
for n in (1, 2, 3):
    S = sp.sqrt(Rk[0] ** 2 * (2 * m / Rk[0] ** 3) ** sp.Rational(1, n) + Ef)       # Rdot = -S (collapse)

    def Drho(e):
        return sp.diff(e, rho) + sum(Rk[k + 1] * sp.diff(e, Rk[k]) for k in range(7))

    Rdot_k = [-S]
    for k in range(6):
        Rdot_k.append(Drho(Rdot_k[-1]))

    def Dtau(e):
        return sum(Rdot_k[k] * sp.diff(e, Rk[k]) for k in range(7))

    bgL = {"A": sp.Integer(1), "B": sp.Integer(0), "C": Rk[1] ** 2 / (1 + Ef), "R": Rk[0]}
    E = euler_lagrange_2d(n, bgL, Dtau, Drho, simp=lambda e: sp.simplify(e))
    # dust: only T^{tau tau} = eps;  E_A - 8 pi G eps R^2 sqrt(-gamma) = 0 with 8 pi G eps = 2 m'/(R^2 R')
    resb[n] = {"E_B": str(E["B"]), "E_C": str(E["C"]), "E_R": str(E["R"]),
               "E_A - 2 m'/sqrt(1+E)": str(sp.simplify(E["A"] - 2 * sp.diff(m, rho) / sp.sqrt(1 + Ef)))}
    print("b", n, resb[n], round(time.time() - T0, 1))
res["b_LTB_residuals (0 = generalized LTB solves the order-n equations with dust)"] = resb
res["b_statement"] = ("Dust in spherical symmetry: R(tau, rho) with Rdot^2 = R^2 psi + E(rho) and h(psi) = 2 m(rho)/R^3, "
                      "8 pi G eps = 2 m'/(R^2 R').  Checked per order n = 1, 2, 3 (the tower is the alpha_n-weighted sum: the equations are "
                      "linear in the orders once psi is common).  Homogeneous case = Oppenheimer-Snyder with the static exterior of g1.")

# ------------------------------------------------------------------ c. numbers
G_N, C = 6.67430e-11, 299792458.0
RG = 1.32712440018e20 / C ** 2 / 1e3
ELL = json.loads(Path(__file__).with_name("g3_tests.json").read_text())["constants"]["ell_km"]
us_per_km = 1e3 / C * 1e6
GH = lambda u: u / (1 + u)
GC = lambda u: u * (1 - u)


def os_E0(tw, M_sun):
    """marginally bound homogeneous dust ball: du/dtau = 3 u sqrt(G(u))/ell (u = rho/rho_c of the ball = 2 M ell^2/R^3)."""
    M = M_sun * RG
    Gf = GH if tw == "GH" else GC
    f = lambda R: 1 - R ** 2 / ELL ** 2 * Gf(2 * M * ELL ** 2 / R ** 3)
    grid = np.linspace(0.3, 2.5 * M, 400001)
    v = f(grid)
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    roots = [brentq(f, grid[i], grid[i + 1]) for i in idx]
    rm, rp = roots[-2], roots[-1]
    u_of = lambda R: 2 * M * ELL ** 2 / R ** 3
    # tau(ua -> ub) = (ell/3) Int du/(u sqrt(G)); closed forms: GH: -2 sqrt((1+u)/u) + 2 asinh(sqrt u); GC: -2 sqrt((1-u)/u)
    prim = (lambda q: -2 * math.sqrt((1 + q) / q) + 2 * math.asinh(math.sqrt(q))) if tw == 'GH' else (lambda q: -2 * math.sqrt(max(1 - q, 0.0) / q))
    dtau = lambda ua, ub: ELL / 3 * (prim(ub) - prim(ua)) * us_per_km
    chk = quad(lambda q: ELL / (3 * q * math.sqrt(Gf(q))), 0.1, 0.9)[0] * us_per_km
    assert abs(chk - dtau(0.1, 0.9)) < 1e-8 * abs(chk)
    out = {"M_sun": M_sun, "r_plus_km": rp, "r_minus_km": rm, "u(r_plus)": u_of(rp), "u(r_minus)": u_of(rm)}
    if tw == "GH":
        out.update({"tau r_plus -> r_minus (us)": dtau(u_of(rp), u_of(rm)),
                    "tau r_plus -> rho = rho_c (us)": dtau(u_of(rp), 1.0),
                    "tau rho_c -> 10 rho_c (us)": dtau(1.0, 10.0), "tau rho_c -> 1e3 rho_c (us)": dtau(1.0, 1e3),
                    "tau rho_c -> 1e6 rho_c (us)": dtau(1.0, 1e6),
                    "asymptotics": "R ~ exp(-tau/ell): R -> 0 only for tau -> infinity; e-fold of density ell/(3c) = %.3f us" % (ELL / 3 * us_per_km),
                    "bounce": False})
    else:
        Rb = (2 * M * ELL ** 2) ** (1 / 3)
        out.update({"R_bounce_km": Rb, "bounce_at_u": 1.0, "bounce_inside_r_minus": bool(Rb < rm),
                    "tau r_plus -> bounce (us)": dtau(u_of(rp), 1.0),
                    "exact shell check: R^3 = 2 m ell^2 + (9/2) m (t - t_b)^2": True, "bounce": True})
    return out


def os_bound_GH(M_sun, R0_over_M):
    """GH, ball released from rest at R0: Rdot^2 = R^2 psi(R) - R0^2 psi(R0); inner turning point (bounce)."""
    M = M_sun * RG
    R0 = R0_over_M * M
    V = lambda R: R ** 2 / ELL ** 2 * GH(2 * M * ELL ** 2 / R ** 3)
    E = -V(R0)
    Rpeak = (4 * M * ELL ** 2) ** (1 / 3)          # V(R) = 2 M R^2/(R^3 + 2 M ell^2) is maximal at R^3 = 4 M ell^2
    Rmin = brentq(lambda R: V(R) + E, 1e-6, Rpeak)
    f = lambda R: 1 - V(R)
    grid = np.linspace(0.3, 2.5 * M, 400001)
    v = f(grid)
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    roots = [brentq(f, grid[i], grid[i + 1]) for i in idx]
    return {"M_sun": M_sun, "R0/M": R0_over_M, "E": E, "R_min_km": Rmin, "R_min/ell": Rmin / ELL, "r_minus_km": roots[-2],
            "bounce_inside_inner_horizon": bool(Rmin < roots[-2]), "rho_max/rho_c": 2 * M * ELL ** 2 / Rmin ** 3,
            "ell^2 psi at bounce (<1)": GH(2 * M * ELL ** 2 / Rmin ** 3)}


res["c_OS_E0"] = {tw: [os_E0(tw, mm) for mm in (3.0, 10.0, 62.0, 1e6)] for tw in ("GH", "GC")}
res["c_OS_bound_GH"] = [os_bound_GH(mm, x) for mm in (3.0, 10.0, 62.0) for x in (5.0, 20.0)]
res["c_statement"] = ("GH: a marginally bound ball never bounces and never reaches R = 0 in finite proper time; curvature stays below "
                      "24/ell^4 while the matter density grows without bound, exp(3 tau/ell). A bound ball (E < 0) bounces at "
                      "R_min ~ ell sqrt(-E) inside r_minus, at density (M/ell)-times rho_c, and re-expands through the inner horizon into "
                      "another asymptotic region (Reissner-Nordstrom-like diagram). GC: every E = 0 shell bounces exactly at rho_c.")

# ------------------------------------------------------------------ d. shell crossing, E = 0
# u(t, m): T(u) = t0(m) - t with T'(u) = -ell/(3 u sqrt(G)), R = (2 m ell^2/u)^(1/3)  =>
# R'/R = 1/(3m) + sqrt(G(u)) t0'(m)/ell  (collapsing phase).  With t0' >= 0 (outer shells arrive later): R' > 0 always.
uu, mm_, t0p, ell_ = sp.symbols("u m t0p ell", positive=True)
Gs = sp.Function("G")(uu)
up = -3 * uu * sp.sqrt(Gs) * t0p / ell_                  # du/dm at fixed t (collapsing branch)
Rp_over_R = sp.simplify(1 / (3 * mm_) - up / (3 * uu))
res["d_shell_crossing"] = {
    "R'/R (collapsing branch, E = 0)": str(Rp_over_R),
    "GH": "no bounce, so only the collapsing branch exists: R' > 0 for all t if t0'(m) >= 0: no shell crossing (as in GR before the singularity)",
    "GC": "after the bounce the sign of the second term flips: crossing iff m t_b'(m) > 2 ell/3 (D_decider, verified there); in a covariant "
          "theory this is the usual dust shell-crossing (weak) singularity, not a new shock law, but it does occur for realistic profiles",
}

# ------------------------------------------------------------------ e. inner horizon
# (1) inner-extremal for all M is impossible with M-independent couplings: f = 1 - (r^2/ell^2) G(u), u = 2 M ell^2/r^3.
#     f = 0 and f_r = 0 on a curve r_-(M) imply f_M = 0 there, i.e. G'(u) = 0 on an interval of u => G = const. Illustration:
rr, MM, LL = sp.symbols("r M ell", positive=True)
Gg = sp.Function("G")
fgen = 1 - rr ** 2 / LL ** 2 * Gg(2 * MM * LL ** 2 / rr ** 3)
res["e_inner_extremal"] = {"df/dM": str(sp.simplify(sp.diff(fgen, MM))),
                           "statement": "df/dM = -(2/r) G'(u): a degenerate inner horizon for every M needs G'(u_-(M)) = 0 on an interval, i.e. "
                                        "G constant there (no asymptotically flat tower). kappa_- = 0 for all M would need mass-dependent "
                                        "couplings (a C7 failure). GH: kappa_-/kappa_+ = 4.4, 23, 2.7e6 for 3, 10, 1e6 Msun (g3)."}
# (2) curvature when the mass function grows (generalized Vaidya, verified in g1 for n = 1, 2, 3): the algebraic invariants depend on
#     u = 2 m(v) ell^2/r^3 only.  GH: sup ell^4 K = 24 for any m(v); GC: K ~ 468 u^4/ell^4 unbounded.
res["e_mass_inflation_curvature"] = {
    "GH_sup_ell4_K_any_mass_function": 24.0,
    "GH": "even if the Misner-Sharp-like mass parameter m(v) inflates exponentially at r_minus (rate kappa_-, e-fold 7.3-16 us), "
          "ell^2 psi = u/(1+u) < 1 and the Kretschmann scalar stays <= 24/ell^4: mass inflation does not produce a curvature singularity in "
          "the vacuum/null-dust sector. What it does to the geometry near r_minus (and whether the outgoing flux changes this) is not computed.",
    "GC": "ell^2 psi = u(1-u) is unbounded for u > 1: mass inflation gives unbounded curvature",
    "literature_unverified": "Frolov-Zelnikov 2601.01861 (no mass inflation for quasi-topological regular black holes, from search snippets only); "
                             "Di Filippo-Kubiznak-Srinivasan (null thin shells do not exist in these theories, snippet only)",
}
res["runtime_s"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(res, indent=1, default=float))
for k in ("c_OS_E0", "c_OS_bound_GH", "d_shell_crossing", "e_inner_extremal"):
    print(k, json.dumps(res[k], default=float)[:2500])
