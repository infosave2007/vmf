#!/usr/bin/env python3
"""Claim 1.1: how much does W move in nuclear matter, and how much physics does it carry.

Part A: repo solver (law2.solve_zero_t_state) for the Bridge8 winner.
Part B: own independent solver (own Fermi integrals by quadrature, own root finding).
Part C: freeze W = W0 (plain RMF with sigma^3+sigma^4+sigma^6, omega^4, omega-rho) and compare.
"""
import json, math, os, sys
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import root, brentq
from scipy.integrate import quad

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "verification"))
sys.path.insert(0, REPO)
import nvg_two_condensate_unified_audit as law2
import nvg_unified_calibration_envelope_probe as b6

OUT = {}
p = b6.calibrate_envelope_point(0.16, 0.62, 60.0, zeta_rmf=0.0165)
fp = p.to_frozen_dict()
OUT["winner_params_recomputed"] = fp
hc = p.hbar_c
hc3 = hc**3

# ---------- Part A: repo solver ----------
rowsA = []
for x in [0.25, 0.5, 1, 2, 3, 4, 6, 8, 10]:
    n = x * 0.16 * hc3
    snm = law2.solve_zero_t_state(p, 0.5 * n, 0.5 * n)
    pnm = law2.solve_zero_t_state(p, 0.0, n)
    try:
        be = law2.solve_beta_point(p, x * 0.16)
        wb = be["W_MeV"] / p.W0
    except Exception as e:  # noqa
        wb = None
    rowsA.append({"n_over_n0": x, "W_over_W0_SNM": snm["W"] / p.W0, "W_over_W0_PNM": pnm["W"] / p.W0,
                  "W_over_W0_beta": wb, "Mstar_over_M_SNM": snm["M"] / p.M_N,
                  "gW_dW_MeV_SNM": p.g_W * (snm["W"] - p.W0), "Phi_s_MeV_SNM": snm["Phi"], "gomA0_MeV_SNM": p.g_omega * snm["A0"]})
OUT["partA_repo_solver"] = rowsA

# ---------- Part B: own independent solver ----------
W0, lam, MN = 859.0, 1.05, 939.0
gW = MN / W0
q = 782.6 / W0
c2, b3, b4, b6v = fp["c2_MeV2"], fp["b3"], fp["b4"], fp["b6_MeV_minus2"]
gom, grho, zg, Lv, mrho = fp["g_omega"], fp["g_rho"], fp["zeta_g"], fp["Lambda_v"], 775.3

def ns_quad(kf, M):
    return quad(lambda k: k * k * M / math.sqrt(k * k + M * M), 0, kf)[0] / math.pi**2
def eps_quad(kf, M):
    return quad(lambda k: k * k * math.sqrt(k * k + M * M), 0, kf)[0] / math.pi**2
def Uch(P):
    return 0.5 * c2 * P**2 + b3 * MN * P**3 / 3 + 0.25 * b4 * P**4 + b6v * P**6 / 6
def dUch(P):
    return c2 * P + b3 * MN * P**2 + b4 * P**3 + b6v * P**5

def own_state(n_p, n_n, freezeW=False, guess=None):
    kp = (3 * math.pi**2 * n_p) ** (1 / 3) if n_p > 0 else 0.0
    kn = (3 * math.pi**2 * n_n) ** (1 / 3) if n_n > 0 else 0.0
    nB, n3 = n_p + n_n, n_p - n_n
    def res(x):
        W, P, A = x
        if freezeW:
            W = W0
        M = gW * W - P
        if M <= 1:
            return [1e9, 1e9, 1e9]
        ns = ns_quad(kp, M) + ns_quad(kn, M)
        mr2 = mrho**2 + 2 * Lv * gom**2 * grho**2 * A * A
        r0 = 0.5 * grho * n3 / mr2
        rW = 0.0 if freezeW else (lam * W * (W * W - W0 * W0) + gW * ns - q * q * W * A * A) / 1e8
        if freezeW:
            rW = (x[0] - W0) / 1e2
        rP = (dUch(P) - ns) / 1e7
        rA = ((q * q * W * W + zg * q**4 * A * A + 2 * Lv * gom**2 * grho**2 * r0 * r0) * A - gom * nB) / 1e8
        return [rW, rP, rA]
    g = guess or [W0, 300.0 * min(1.0, (nB / (0.16 * hc3)) ** (1 / 3)) + 50, 20.0 * (nB / (0.16 * hc3)) ** 0.6]
    sol = root(res, g, method="hybr", tol=1e-13)
    if not sol.success or max(abs(v) for v in res(sol.x)) > 1e-8:
        sol = root(res, [W0, 350.0, 25.0], method="lm", tol=1e-13)
    W, P, A = sol.x
    if freezeW:
        W = W0
    M = gW * W - P
    mr2 = mrho**2 + 2 * Lv * gom**2 * grho**2 * A * A
    r0 = 0.5 * grho * n3 / mr2
    eps = (eps_quad(kp, M) + eps_quad(kn, M) + 0.25 * lam * (W * W - W0 * W0) ** 2 + Uch(P)
           + 0.5 * q * q * W * W * A * A + 0.75 * zg * q**4 * A**4 + 0.5 * mrho**2 * r0 * r0
           + 3 * Lv * gom**2 * grho**2 * A * A * r0 * r0)
    return {"W": W, "Phi": P, "A0": A, "M": M, "eps": eps, "resid": float(max(abs(v) for v in res([W, P, A])))}

rowsB = []
for x in [1, 2, 3, 4, 6, 8, 10]:
    n = x * 0.16 * hc3
    s = own_state(0.5 * n, 0.5 * n)
    rowsB.append({"n_over_n0": x, "W_over_W0_SNM_own": s["W"] / W0, "Mstar_over_M_own": s["M"] / MN,
                  "E_over_A_minus_M_MeV_own": s["eps"] / n - MN, "resid": s["resid"]})
OUT["partB_own_solver"] = rowsB
wA = [r["W_over_W0_SNM"] for r in rowsA if r["n_over_n0"] >= 1]
wP = [r["W_over_W0_PNM"] for r in rowsA if r["n_over_n0"] >= 1]
wBt = [r["W_over_W0_beta"] for r in rowsA if r["n_over_n0"] >= 1 and r["W_over_W0_beta"]]
OUT["summary_W"] = {
    "SNM_min_max_W_over_W0_n0_to_10n0": [min(wA), max(wA)],
    "SNM_max_abs_dev_from_1": max(abs(v - 1) for v in wA),
    "SNM_spread_n0_to_10n0": max(wA) - min(wA),
    "PNM_max_abs_dev_from_1": max(abs(v - 1) for v in wP),
    "beta_max_abs_dev_from_1": max(abs(v - 1) for v in wBt),
    "own_vs_repo_max_diff_W_over_W0": max(abs(a["W_over_W0_SNM_own"] - next(r for r in rowsA if r["n_over_n0"] == a["n_over_n0"])["W_over_W0_SNM"]) for a in rowsB),
}

# ---------- Part C: freeze W = W0, compare observables (own solver, same couplings, NO recalibration) ----------
def sat_props(freezeW):
    f = lambda nf: own_state(0.5 * nf * hc3, 0.5 * nf * hc3, freezeW)
    e = lambda nf: f(nf)["eps"] / (nf * hc3) - MN
    # saturation density: minimum of E/A
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(e, bounds=(0.12, 0.20), method="bounded", options={"xatol": 1e-9})
    n0 = r.x
    h = 0.004
    K = 9 * n0 * n0 * (e(n0 + h) - 2 * e(n0) + e(n0 - h)) / h**2
    return {"n0_fm3": n0, "E_over_A_MeV": e(n0), "K_MeV": K, "Mstar_over_M": f(n0)["M"] / MN}
OUT["partC_saturation_dynamicW"] = sat_props(False)
OUT["partC_saturation_frozenW"] = sat_props(True)
cmp = []
for x in [1, 2, 4, 6, 10]:
    n = x * 0.16 * hc3
    for label, (a, b) in {"SNM": (0.5 * n, 0.5 * n), "PNM": (0.0, n)}.items():
        d = own_state(a, b, False); fz = own_state(a, b, True)
        cmp.append({"n_over_n0": x, "matter": label, "E_A_dyn_MeV": d["eps"] / n - MN, "E_A_frozen_MeV": fz["eps"] / n - MN,
                    "dE_A_MeV": fz["eps"] / n - d["eps"] / n, "Mstar_dyn": d["M"] / MN, "Mstar_frozen": fz["M"] / MN})
OUT["partC_frozenW_vs_dynamic"] = cmp
# share of nucleon mass shift carried by W at n0
s0 = own_state(0.08 * hc3, 0.08 * hc3)
OUT["mass_shift_split_at_n0"] = {"gW_dW_MeV": gW * (s0["W"] - W0), "minus_Phi_s_MeV": -s0["Phi"],
                                 "W_share_of_mass_shift": gW * (s0["W"] - W0) / (s0["M"] - MN)}
json.dump(OUT, open(os.path.join(os.path.dirname(__file__), "c11_w_field.json"), "w"), indent=1)
print(json.dumps({k: OUT[k] for k in ["summary_W", "partC_saturation_dynamicW", "partC_saturation_frozenW", "mass_shift_split_at_n0"]}, indent=1))
for r in rowsA: print(r)
for r in rowsB: print(r)
for r in cmp: print(r)
print({k: fp[k] for k in ["g_s_ch","g_omega","g_rho","b3","b4","b6_MeV_minus2","zeta_RMF","Lambda_v","g_W","c2_MeV2"]})
