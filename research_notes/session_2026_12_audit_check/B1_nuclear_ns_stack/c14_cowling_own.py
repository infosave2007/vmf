#!/usr/bin/env python3
"""Own relativistic Cowling l=2 f / g1 / g2 for the NVG-Bridge8 winner at 1.4 Msun (no repo imports).
Equations in the (U, V) form (U = r^2 e^{lam/2} xi_r, V = dP/(eps+P)):
  dU/dr = (g/cs2) U + e^{lam/2} [ l(l+1) e^{nu}/w^2 - r^2/cs2 ] V
  dV/dr = e^{lam/2-nu} (w^2 - N^2)/r^2 U + g (1/ce2 - 1/cs2) V,   N^2 = g^2 (1/ce2 - 1/cs2) e^{nu-lam}, g = nu'/2
Centre: U = r^{l+1}, V = w^2 e^{-nu_c} r^l / l. Surface: V = g e^{-lam/2} U / r^2 (Lagrangian dP = 0).
Different variables than the repo code (W, V_repo), own background, own sound speeds."""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import own_rmf as o
fp = json.load(open(os.path.join(HERE, "c11_w_field.json")))["winner_params_recomputed"]
state = o.nvg_state_factory(fp)
C_KM_S = 299792.458
N_T = 0.0785

# ---- core table with ce2 (beta-eq) and cs2 (frozen composition) ----
def lept_eps(n_l, m):
    if n_l <= 0: return 0.0
    return o.kin((3 * math.pi**2 * n_l) ** (1 / 3), m)[0]
def frozen_eps(nf, xp, xe, xmu):
    n = nf * o.HC3
    return (state(xp * n, (1 - xp) * n)["eps"] + lept_eps(xe * n, o.ME) + lept_eps(xmu * n, o.MMU)) / o.HC3
rows = []
ns = np.unique(np.concatenate([np.linspace(N_T, 0.30, 60), np.linspace(0.30, 1.2, 120)]))
for nf in ns:
    b = o.beta_point(state, float(nf)); h = 2e-4 * nf
    bp, bm = o.beta_point(state, nf + h), o.beta_point(state, nf - h)
    ce2 = nf * (bp["eps"] - 2 * b["eps"] + bm["eps"]) / h**2 / ((bp["eps"] - bm["eps"]) / (2 * h))
    mu = b["mu_e"]; n = nf * o.HC3
    xe = max(mu * mu - o.ME**2, 0) ** 1.5 / (3 * math.pi**2) / n
    xmu = max(mu * mu - o.MMU**2, 0) ** 1.5 / (3 * math.pi**2) / n
    f0, f1, f2 = frozen_eps(nf - h, b["xp"], xe, xmu), frozen_eps(nf, b["xp"], xe, xmu), frozen_eps(nf + h, b["xp"], xe, xmu)
    cs2 = nf * (f2 - 2 * f1 + f0) / h**2 / ((f2 - f0) / (2 * h))
    rows.append((nf, b["P"], b["eps"], ce2, cs2, xmu))
T = np.array(rows)
core_lp = np.log(T[:, 1])
eos = o.EOSTable(T[:, 1], T[:, 2])
p_trans = float(T[0, 1])
def ce2_of(P):
    if P >= p_trans: return float(np.interp(math.log(P), core_lp, T[:, 3]))
    return 1.0 / eos.eps_dedp(P)[1]
def cs2_of(P):
    if P >= p_trans: return float(np.interp(math.log(P), core_lp, T[:, 4]))
    return 1.0 / eos.eps_dedp(P)[1]

def background(pc, psurf=1e-9):
    def rhs(r, v):
        m, P, ph = v
        e, _ = eos.eps_dedp(max(P, 0.3 * psurf)); ek, pk = e * o.KCONV, P * o.KCONV
        dph = (m + 4 * math.pi * r**3 * pk) / (r * (r - 2 * m))
        return [4 * math.pi * r * r * ek, -(ek + pk) * dph / o.KCONV, dph]
    ev = lambda r, v: v[1] - psurf
    ev.terminal = True; ev.direction = -1
    s = solve_ivp(rhs, (1e-5, 40), [0, pc, 0], method="DOP853", rtol=1e-11, atol=1e-16, events=[ev], dense_output=True, max_step=0.02)
    R = s.t[-1]; M = s.y[0, -1]
    off = 0.5 * math.log(1 - 2 * M / R) - s.y[2, -1]
    return s, R, M, off

def residual(bgt, f_hz, ell=2, baro=False, profile=False):
    s, R, M, off = bgt
    w2 = (2 * math.pi * f_hz / C_KM_S) ** 2
    def rhs(r, y):
        U, V = y
        m, P, ph = s.sol(r); ph += off; P = max(P, 1e-9)
        pk = P * o.KCONV
        g = (m + 4 * math.pi * r**3 * pk) / (r * (r - 2 * m))
        el2 = 1 / math.sqrt(1 - 2 * m / r); enu = math.exp(2 * ph)
        ce2 = ce2_of(P); cs2 = ce2 if (baro or P < p_trans) else cs2_of(P)
        d = 1 / ce2 - 1 / cs2
        N2 = g * g * d * enu / el2**2
        return [g / cs2 * U + el2 * (ell * (ell + 1) * enu / w2 - r * r / cs2) * V,
                el2 / enu * (w2 - N2) / (r * r) * U + g * d * V]
    r0 = 0.01
    enu_c = math.exp(2 * (s.sol(r0)[2] + off))
    sol = solve_ivp(rhs, (r0, R), [r0 ** (ell + 1), w2 / enu_c * r0**ell / ell], method="DOP853", rtol=1e-9, atol=1e-30, max_step=0.05,
                    dense_output=profile)
    U, V = sol.y[:, -1]
    g = M / (R * (R - 2 * M)); el2 = 1 / math.sqrt(1 - 2 * M / R)
    res = (V - g * U / (el2 * R * R)) / (abs(V) + abs(g * U / (el2 * R * R)))
    if profile:
        return res, sol
    return res

def roots(bgt, f_lo, f_hi, n, **kw):
    fs = np.linspace(f_lo, f_hi, n); rs = [residual(bgt, f, **kw) for f in fs]; out = []
    for a, b_, ra, rb in zip(fs[:-1], fs[1:], rs[:-1], rs[1:]):
        if ra * rb < 0:
            out.append(brentq(lambda f: residual(bgt, f, **kw), a, b_, xtol=1e-4))
    return out

OUT = {}
for mt in (1.4,):
    pc = brentq(lambda p_: background(p_)[2] / o.MSUN_KM - mt, 30.0, 90.0, xtol=1e-7)
    bgt = background(pc); R = bgt[1]
    f_roots = roots(bgt, 1500.0, 3200.0, 35)
    g_roots = roots(bgt, 100.0, 260.0, 161)
    baro = roots(bgt, 35.0, 360.0, 131, baro=True)
    nodes = {}
    for f in g_roots[-3:]:
        _, sol = residual(bgt, f, profile=True)
        rr = np.linspace(0.05, 0.999 * R, 4000); V = sol.sol(rr)[1]; U = sol.sol(rr)[0]
        nodes[f"{f:.3f}"] = {"V_nodes": int(np.sum(V[1:] * V[:-1] < 0)), "U_nodes": int(np.sum(U[1:] * U[:-1] < 0))}
    OUT[f"M{mt}"] = {"Pc": pc, "R_km": R, "f_candidates_Hz": f_roots, "low_freq_roots_Hz_100_260": g_roots, "node_counts": nodes,
                     "barotropic_null_roots_35_360Hz": baro,
                     "repo_values": {"nu_f_kHz": 2.128, "nu_g1_Hz": 199.92, "nu_g2_Hz": 126.60, "R_km": 12.958}}
    print(json.dumps(OUT[f"M{mt}"], indent=1, default=float))
json.dump(OUT, open(os.path.join(HERE, "c14_cowling_own.json"), "w"), indent=1, default=float)
