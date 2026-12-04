#!/usr/bin/env python3
"""Adversarial re-check of quantum_thermal/result.json (independent code; only constants shared).

A  thermal coefficient c from Pi = (T^2/24) sum_j d^4V/dphi_i^2 dphi_j^2 + gauge + fermion; counting variants; LO Tc.
B  sympy: the a0 + a4 W^4 + b W^4 ln W 'theorem'; counterexample outside the class.
C  sympy: S3 shift of U''(0) from a loop B W^4 ln W^2; numbers; pure MS-bar sign near W = 0; round-3 vector offset.
D  daisy variants: linear-in-m^2 pieces; Debye mass vs 2 pi T; heavy-mode (exact J_B') replacement.
E  EOS: T_D for |1+w| <= 0.01 vs g*.
F  independent O(3) bounces for the Paper-2 dilaton (favourable variant): spot checks at 50, 100 MeV;
   early-universe nucleation temperature for E^1/4 = 250 and 517 MeV including the vacuum term in H.
G  minimal boson mass.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
OUT = HERE / "refute_partial.json"
t0 = time.time()
PI = math.pi
W0, LAM, M_N, M_OM, G_OM = 859.0, 1.05, 939.0, 782.6, 10.12
GS, QP = M_N / W0, M_OM / W0
HBARC = 197.3269804
G_N = 6.70883e-45
res: dict = {}


def dump():
    OUT.write_text(json.dumps(res, indent=1, default=float))


# ------------------------------------------------------------------ A: thermal coefficient
p1, p2, lam, T = sp.symbols("phi1 phi2 lambda T", real=True)
V = lam / 4 * (p1 ** 2 + p2 ** 2) ** 2
Pi_O2 = sp.simplify(T ** 2 / 24 * sum(sp.diff(V, p1, 2, pj, 2) for pj in (p1, p2)))
V1 = lam / 4 * p1 ** 4
Pi_real = sp.simplify(T ** 2 / 24 * sp.diff(V1, p1, 4))
cA = {}
c_scal_O2 = float(Pi_O2.subs({lam: LAM, T: 1}))          # lambda/3
c_scal_real = float(Pi_real.subs({lam: LAM, T: 1}))      # lambda/4
c_vec3, c_vec2 = QP ** 2 / 4, QP ** 2 / 6
c_N8, c_N4 = GS ** 2 / 3, GS ** 2 / 6
c_N8_wrongfactor = 2 * GS ** 2 / 3                       # fermion 1/24 per dof in V instead of 1/48
variants = {
    "claimed O(2)+3pol+8N": c_scal_O2 + c_vec3 + c_N8,
    "real scalar (no Goldstone)+3pol+8N": c_scal_real + c_vec3 + c_N8,
    "O(2)+2pol+8N": c_scal_O2 + c_vec2 + c_N8,
    "real+2pol+8N": c_scal_real + c_vec2 + c_N8,
    "O(2)+3pol+4N (one Dirac)": c_scal_O2 + c_vec3 + c_N4,
    "O(2)+3pol+8N fermion factor doubled (error)": c_scal_O2 + c_vec3 + c_N8_wrongfactor,
}
E3 = QP ** 3 / (4 * PI)
for k, c in variants.items():
    T0v = W0 * math.sqrt(LAM / c)
    D = c / 2
    Tcv = T0v / math.sqrt(1 - E3 ** 2 / (LAM * D))
    cA[k] = {"c": c, "T0_MeV": T0v, "Tc_LO_3pol_cubic_MeV": Tcv}
res["A_thermal_c"] = {"Pi_O2_sympy": str(Pi_O2), "Pi_real_sympy": str(Pi_real),
                      "parts": {"lambda/3": c_scal_O2, "q^2/4": c_vec3, "gs^2/3": c_N8}, "variants": cA,
                      "full_function_check": "J_B'(0) = pi^2/12, -J_F'(0) = pi^2/24 -> c = sum n_b k_b/12 + sum n_f k_f/24"}
# numerical check of J'(0)
jbp = quad(lambda x: 0.5 * x / (math.expm1(x)), 0, 80)[0]
jfp = quad(lambda x: 0.5 * x / (math.exp(x) + 1), 0, 80)[0]
res["A_thermal_c"]["JBprime0_vs_pi2_12"] = [jbp, PI ** 2 / 12]
res["A_thermal_c"]["minusJFprime0_vs_pi2_24"] = [jfp, PI ** 2 / 24]
dump()

# ------------------------------------------------------------------ B: theorem
W, W0s, a0, a4, b, m2 = sp.symbols("W W0 a0 a4 b m2", positive=True)
a4r, br = sp.symbols("a4r br", real=True)
U = a0 + a4r * W ** 4 + br * W ** 4 * sp.log(W)
sol = sp.solve([sp.diff(U, W).subs(W, W0s), sp.diff(U, W, 2).subs(W, W0s) - m2], [a4r, br], dict=True)[0]
Us = sp.simplify(U.subs(sol))
dU = sp.simplify(sp.expand_log(Us - a0, force=True))
target = sol[br] * W ** 4 * (sp.log(W / W0s) - sp.Rational(1, 4))
diff_zero = sp.simplify(sp.expand_log(dU - target, force=True))
lim_curv = sp.limit(sp.diff(Us, W, 2), W, 0, "+")
lim_ratio = sp.limit(dU / W ** 4, W, 0, "+")
# outside the class: add a2 W^2 -> minimum at 0 possible with a minimum at W0
a2 = sp.symbols("a2", real=True)
U2 = a2 * W ** 2 + a4r * W ** 4 + br * W ** 4 * sp.log(W / W0s)
sol2 = sp.solve([sp.diff(U2, W).subs(W, W0s), sp.diff(U2, W, 2).subs(W, W0s) - m2], [a4r, br], dict=True)[0]
U2s = sp.simplify(U2.subs(sol2))
ex = {W0s: 1, m2: 1, a2: sp.Rational(1, 10)}
U2n = sp.lambdify(W, U2s.subs(ex), "mpmath")
import mpmath as mp
xs = [mp.mpf(i) / 1000 for i in range(1, 1500)]
vals = [U2n(x) for x in xs]
barrier = max(vals[:900])
res["B_theorem"] = {
    "b_solution": str(sol[br]), "a4_solution": str(sol[a4r]),
    "U_minus_U0_minus_target_simplifies_to": str(diff_zero),
    "U''(0+)": str(lim_curv), "lim (U-U0)/W^4 as W->0+": str(lim_ratio),
    "result": "b = m^2/(4 W0^2) > 0 iff W0 is a (non-degenerate) minimum; U - U(0) = b W^4 [ln(W/W0) - 1/4] < 0 for 0 < W < W0 e^(1/4); U''(0) = 0, so W = 0 is a degenerate (quartic-log) maximum. Holds; class-restricted.",
    "counterexample_outside_class": {"a2": 0.1, "W0": 1, "m2": 1, "b": str(sol2[br].subs(ex)),
                                     "U(0.01)": float(U2n(mp.mpf("0.01"))), "barrier_max_on_(0,0.9)": float(barrier),
                                     "U(W0)": float(U2n(1)),
                                     "statement": "with an a2 W^2 term (S3 class) W = 0 can be a local minimum while W0 stays the minimum; so the theorem is specific to the scale-Ward-identity class"},
}
dump()

# ------------------------------------------------------------------ C: S3 shift and nucleon sign
Bs = sp.symbols("B", real=True)
c0, c2, c4 = sp.symbols("c0 c2 c4", real=True)
g = Bs * W ** 4 * sp.log(W ** 2 / W0s ** 2)
ct = c0 + c2 * W ** 2 + c4 * W ** 4
eqs = [(g + ct).subs(W, W0s), sp.diff(g + ct, W).subs(W, W0s), sp.diff(g + ct, W, 2).subs(W, W0s)]
cs = sp.solve(eqs, [c0, c2, c4], dict=True)[0]
dU2_0 = sp.simplify(2 * cs[c2])
Bnum = (3 * QP ** 4 - 8 * GS ** 4) / (64 * PI ** 2)
shift = float(dU2_0.subs({Bs: Bnum, W0s: W0}))
shift_closed = (3 * M_OM ** 4 - 8 * M_N ** 4) / (16 * PI ** 2 * W0 ** 2)
# nucleon alone
BN = -8 * GS ** 4 / (64 * PI ** 2)
# T4 value at 0 (Taylor through 4th order at W0) for W^4 ln(W^2/W0^2)
Wv = sp.symbols("Wv", positive=True)
gg = Wv ** 4 * sp.log(Wv ** 2 / W0s ** 2)
tay0 = sum(sp.diff(gg, Wv, k).subs(Wv, W0s) / sp.factorial(k) * (-W0s) ** k for k in range(5))
vec_offset = -3 * M_OM ** 4 / (128 * PI ** 2) / HBARC ** 3
# pure MS-bar (no conditions): nucleon loop near 0
mu = math.sqrt(2 * LAM) * W0
def nucl_ms(Wx):
    m = GS * Wx
    return -8 * m ** 4 * (math.log(m * m / mu ** 2) - 1.5) / (64 * PI ** 2)
res["C_S3_shift"] = {
    "Delta_U''(0)_sympy": str(dU2_0), "counterterms": {str(k): str(v) for k, v in cs.items()},
    "B_nucleon_plus_vector": Bnum, "shift_MeV2": shift, "closed_form_MeV2": shift_closed,
    "nucleon_only_shift_MeV2": float(dU2_0.subs({Bs: BN, W0s: W0})),
    "vector_only_shift_MeV2": float(dU2_0.subs({Bs: 3 * QP ** 4 / (64 * PI ** 2), W0s: W0})),
    "ratio_BW4lnW2_to_U''W2/2_at_0.1W0": abs(Bnum * (0.1 * W0) ** 4 * math.log(0.01)) / (7.614e5 * (0.1 * W0) ** 2 / 2),
    "pure_MSbar_nucleon_loop_at_W=10,50_MeV": [nucl_ms(10.0), nucl_ms(50.0)],
    "pure_MSbar_note": "without vacuum conditions the nucleon loop is +|.| W^4 |ln W| near 0 (stabilising sign) and does not change U''(0); the -43718 MeV^2 is the S3-conditioned value (W^2 counterterm). Both statements in the target are correct.",
    "T4_value_at_0_of_W4ln(W2/W02)_over_W0^4": str(sp.simplify(-tay0 / W0s ** 4)),
    "S3_a0_over_BW0^4": str(sp.simplify(cs[c0] / (Bs * W0s ** 4))),
    "vector_offset_MeV_fm3": vec_offset,
}
dump()

# ------------------------------------------------------------------ D: daisy variants
c = c_scal_O2 + c_vec3 + c_N8
PiL_q = QP ** 2 / 3
PiL_g = (QP ** 2 + 2 * G_OM ** 2) / 3
scal_daisy = -(LAM / PI) * math.sqrt(c)
def long_daisy(PiL):
    return -(QP ** 2 / (4 * PI)) * math.sqrt(PiL)
def JBp(y):
    return quad(lambda x: 0.5 * x * x / (math.sqrt(x * x + y) * math.expm1(math.sqrt(x * x + y))), 0, 80 + math.sqrt(y))[0]
c_L_exact_g = QP ** 2 * JBp(PiL_g) / PI ** 2
dd = {}
for lab, ce in (("LO", c), ("AE_q linear", c + scal_daisy + long_daisy(PiL_q)),
                ("AE_g linear", c + scal_daisy + long_daisy(PiL_g)),
                ("AE_g heavy-mode (exact J_B' for longitudinal, no cubic)", c - QP ** 2 / 12 + c_L_exact_g + scal_daisy),
                ("longitudinal removed entirely + scalar daisy", c - QP ** 2 / 12 + scal_daisy)):
    dd[lab] = {"c_eff": ce, "T0_est_MeV": W0 * math.sqrt(LAM / ce) if ce > 0 else None}
res["D_daisy"] = {"scalar_daisy_dc": scal_daisy, "long_daisy_dc_q": long_daisy(PiL_q), "long_daisy_dc_g": long_daisy(PiL_g),
                  "m_D_over_T_with_nucleons": math.sqrt(PiL_g), "2pi": 2 * PI, "c_L_exact_heavy": c_L_exact_g,
                  "variants": dd,
                  "reported_Tc": {"AE_q": 1086, "AE_g": 3139},
                  "finding": "the 3.1 GeV upper end comes from the Arnold-Espinosa linear term -(q^2/4pi) m_D T^2 with m_D = 8.3 T > 2 pi T, outside the regime where only the static mode is screened; a heavy longitudinal mode can only contribute a positive (Boltzmann-suppressed) amount to the W^2 coefficient (J_B' > 0). Physical range ~0.90-1.2 GeV."}
dump()

# ------------------------------------------------------------------ E: EOS window
U0_q_S3 = 0.973735657375184 * LAM * W0 ** 4 / 4
E517 = LAM * W0 ** 4 / 8
E250 = 250.0 ** 4
def T_D(U0, gstar, tol=0.01):
    # |1+w| = (4/3) r/(r+U0) <= tol -> r = U0 * x, x = tol/(4/3 - tol)
    x = tol / (4 / 3 - tol)
    return (30 * x * U0 / (PI ** 2 * gstar)) ** 0.25
eos = {}
for lab, U0 in (("quartic_S3", U0_q_S3), ("E517", E517), ("E250", E250)):
    eos[lab] = {f"g{g}": T_D(U0, g) for g in (14.25, 25.25, 61.75)}
res["E_eos"] = {"T_D_MeV": eos, "note": "radiation p = rho_r/3 plus vacuum (p = -U0); 1+w = (4/3) rho_r/(rho_r+U0). Reproduces 105.7/89.8/43.4 at g* = 25.25; g* = 61.75 lowers by 0.80, g* = 14.25 raises by 1.15"}
dump()

# ------------------------------------------------------------------ F: thermal functions and bounces (independent)
LN_AB = math.log(16 * PI ** 2) + 1.5 - 2 * 0.5772156649015329
LN_AF = math.log(PI ** 2) + 1.5 - 2 * 0.5772156649015329
def JB_q(y):
    f = lambda x: x * x * math.log(-math.expm1(-math.sqrt(x * x + y)))
    return quad(f, 0, 70 + math.sqrt(y), limit=300, epsabs=1e-13)[0]
def JF_q(y):
    f = lambda x: x * x * math.log1p(math.exp(-math.sqrt(x * x + y)))
    return quad(f, 0, 70 + math.sqrt(y), limit=300, epsabs=1e-13)[0]
JB0, JF0 = -PI ** 4 / 45, 7 * PI ** 4 / 360
uu = np.concatenate([np.linspace(0.3, 3, 300), np.linspace(3, 65, 900)[1:]])
sJB = CubicSpline(uu, [JB_q(u * u) - JB0 for u in uu])
sJF = CubicSpline(uu, [JF_q(u * u) - JF0 for u in uu])
def dJB(y):
    if y < 0.09:
        return PI ** 2 * y / 12 - PI * y ** 1.5 / 6 - y * y / 32 * (math.log(y) - LN_AB) if y > 0 else 0.0
    u = math.sqrt(y)
    return float(sJB(u)) if u < 65 else -JB0
def dJF(y):
    if y < 0.09:
        return -PI ** 2 * y / 24 - y * y / 32 * (math.log(y) - LN_AF) if y > 0 else 0.0
    u = math.sqrt(y)
    return float(sJF(u)) if u < 65 else -JF0
res["F_thermal_function_check"] = {"dJB(0.09) series vs quad": [PI ** 2 * 0.09 / 12 - PI * 0.027 / 6 - 0.0081 / 32 * (math.log(0.09) - LN_AB), JB_q(0.09) - JB0],
                                   "dJF(0.09) series vs quad": [-PI ** 2 * 0.09 / 24 - 0.0081 / 32 * (math.log(0.09) - LN_AF), JF_q(0.09) - JF0]}
dump()


def Vms(Wx, Tx, E):
    if Wx <= 0:
        return 0.0
    y = Wx / W0
    v = E * y ** 4 * (4 * math.log(y) - 1)
    T2 = Tx * Tx
    return v + T2 * T2 / (2 * PI ** 2) * (3 * dJB((QP * Wx) ** 2 / T2) - 8 * dJF((GS * Wx) ** 2 / T2))


def bounce3(E, Tx):
    """Independent O(3) bounce: false vacuum W = 0, true minimum W_t."""
    grid = np.geomspace(1e-4 * Tx, 1.3 * W0, 4000)
    vals = np.array([Vms(w, Tx, E) for w in grid])
    imax = int(np.argmax(vals[: np.argmin(vals) + 1]))
    if imax == 0 or vals[imax] <= 0:
        return None
    wb = minimize_scalar(lambda w: -Vms(w, Tx, E), bounds=(grid[max(imax - 1, 0)], grid[imax + 1]), method="bounded").x
    it = int(np.argmin(vals))
    wt = minimize_scalar(lambda w: Vms(w, Tx, E), bounds=(grid[it - 1], grid[min(it + 1, len(grid) - 1)]), method="bounded").x
    vt = Vms(wt, Tx, E)
    if vt >= 0:
        return {"no_true_lower": True}
    wesc = brentq(lambda w: Vms(w, Tx, E), wb, wt)
    g2 = np.linspace(0, 1.03 * wt, 8001)
    Vs = CubicSpline(g2, [Vms(w, Tx, E) for w in g2])
    dVs = Vs.derivative()
    h = 1e-3 * wt
    m2t = (Vms(wt + h, Tx, E) - 2 * vt + Vms(wt - h, Tx, E)) / h ** 2
    hb = 1e-3 * wb
    m2b = abs((Vms(wb + hb, Tx, E) - 2 * Vms(wb, Tx, E) + Vms(wb - hb, Tx, E)) / hb ** 2)
    rs = 1 / math.sqrt(m2b)
    mt = math.sqrt(max(m2t, 1e-30))

    def rhs(r, z):
        return [z[1], float(dVs(z[0])) - 2 / r * z[1]]
    def cross(r, z):
        return z[0]
    cross.terminal, cross.direction = True, -1
    def turn(r, z):
        return z[1]
    turn.terminal, turn.direction = True, 1

    def shoot(delta, dense=False):
        if delta < 1e-3 * wb:
            x = max(math.log(2e-3 * wb / delta) + math.log(max(math.log(2e-3 * wb / delta), 1.0)), 1e-2)
            x = min(x, 650)
            r0 = x / mt
            z0 = [wt - delta * math.sinh(x) / x, -delta * mt * (x * math.cosh(x) - math.sinh(x)) / (x * x)]
        else:
            r0 = 1e-6 * rs
            a = float(dVs(wt - delta)) / 3
            z0 = [wt - delta + 0.5 * a * r0 * r0, a * r0]
        s = solve_ivp(rhs, (r0, r0 + 4e3 * rs), z0, method="DOP853", rtol=1e-10, atol=1e-12 * wt,
                      events=[cross, turn], dense_output=dense, max_step=0.5 * rs)
        k = 1 if s.t_events[0].size else (-1 if s.t_events[1].size else 0)
        return k, s

    lo, hi = math.log(1e-200 * wt), math.log(wt - wesc)
    for _ in range(140):
        mid = 0.5 * (lo + hi)
        k, _ = shoot(math.exp(mid))
        if k == 1:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    k, s = shoot(math.exp(0.5 * (lo + hi)), dense=True)
    rr = np.linspace(s.t[0], s.t[-1], 40001)
    z = s.sol(rr)
    S_vir = 4 * PI / 3 * np.trapz(rr ** 2 * z[1] ** 2, rr)
    S_dir = 4 * PI * np.trapz(rr ** 2 * (0.5 * z[1] ** 2 + np.array([float(Vs(p)) for p in z[0]])), rr)
    return {"S3_over_T": S_vir / Tx, "S3_direct_over_T": S_dir / Tx, "W_barrier": wb, "W_true": wt,
            "ln_delta": 0.5 * (lo + hi), "U0_over_rho_rad": None}


spot = {}
for lab, E in (("E517", E517), ("E250", E250)):
    for Tx in (50.0, 100.0):
        b3 = bounce3(E, Tx)
        spot[f"{lab}_T{int(Tx)}"] = b3
        print(lab, Tx, b3, time.time() - t0, flush=True)
        res["F_spot_bounces"] = spot
        dump()
res["F_spot_bounces_reported"] = {"E517_T50": 1.885, "E517_T100": 2.426, "E250_T50": 45.50, "E250_T100": 72.97}
dump()


def nucl_needed(Tx, S3T, U0, gstar=25.25):
    H = math.sqrt(8 * PI * G_N / 3 * (PI ** 2 / 30 * gstar * Tx ** 4 + U0))
    return 4 * math.log(Tx / H) + 1.5 * math.log(max(S3T / (2 * PI), 1e-30))


eu = {}
for lab, E, Ts in (("E250", E250, [110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 215, 230]),
                   ("E517", E517, [600, 650, 680, 700, 715])):
    rows = []
    for Tx in Ts:
        try:
            b3 = bounce3(E, float(Tx))
        except Exception as exc:  # report
            b3 = {"error": repr(exc)}
        if b3 and "S3_over_T" in b3:
            b3["needed_nucleation"] = nucl_needed(Tx, b3["S3_over_T"], E)
        rr = PI ** 2 / 30 * 25.25 * Tx ** 4
        rows.append({"T": Tx, **(b3 or {}), "U0_over_rho_rad": E / rr, "w": (rr / 3 - E) / (rr + E)})
        print(lab, Tx, rows[-1], time.time() - t0, flush=True)
        eu[lab] = {"rows": rows}
        res["F_early_universe"] = eu
        dump()
    ok = [r for r in rows if "S3_over_T" in r]
    Tn = None
    for r1, r2 in zip(ok, ok[1:]):
        f1, f2 = r1["S3_over_T"] - r1["needed_nucleation"], r2["S3_over_T"] - r2["needed_nucleation"]
        if f1 * f2 <= 0:
            Tn = r1["T"] + (r2["T"] - r1["T"]) * f1 / (f1 - f2)
    eu[lab]["T_n_MeV"] = Tn
    if Tn:
        rr = PI ** 2 / 30 * 25.25 * Tn ** 4
        eu[lab]["U0_over_rho_rad_at_Tn"] = E / rr
        eu[lab]["w_at_Tn"] = (rr / 3 - E) / (rr + E)
        eu[lab]["accelerating(U0>rho_rad)"] = bool(E > rr)
    eu[lab]["T_eq_vac_rad_MeV"] = (30 * E / (PI ** 2 * 25.25)) ** 0.25
    res["F_early_universe"] = eu
    dump()

# ------------------------------------------------------------------ G: minimal boson
need = 7.614e5 * 16 * PI ** 2 * W0 ** 2
res["G_min_boson"] = {"n_m4_needed_MeV4": need, "m_n1_MeV": need ** 0.25, "m_n3_MeV": (need / 3) ** 0.25}
res["wall_s"] = time.time() - t0
dump()
print("done", res["wall_s"])
