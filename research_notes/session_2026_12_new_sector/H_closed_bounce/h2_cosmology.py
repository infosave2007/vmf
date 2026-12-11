#!/usr/bin/env python3
"""H step 2: closed FLRW on the Hayward tower GH.  Equations (derived in h1_derivation.py), ell = c = 1 inside formulas:
    H^2 = x/(1+x) - k/a^2,    Hdot = k/a^2 - (3/2)(x_m/a^3 + (4/3) x_r/a^4)/(1+x)^2,    x = x_r/a^4 + x_m/a^3.
A. numerical scan: number of roots of H^2 = 0, sign of Hdot at each, comparison with the analytic g_max.
B. direct ODE integration through the bounce (second-order equation, constraint monitored), sup ell^4 K.
C. our universe for Omega_K = -0.0005, -0.002, -0.01.
D. what happens to the ring numbers.
E. the same closed universe on tower GC (for the comparison table).
Status tags in the JSON: 'derived' (algebra), 'computed' (this script), 'memory' (constants / literature from memory),
'repo' (taken from a repo file)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).with_suffix(".json")
res: dict = {}

# ---------------------------------------------------------------- constants (CODATA / IAU, from memory)
c = 299792458.0
G = 6.67430e-11
hbar = 1.054571817e-34
kB = 1.380649e-23
eV = 1.602176634e-19
MeV = 1e6 * eV
GeV = 1e9 * eV
hbarc_MeV_m = 197.3269804e-15
Mpc = 3.0856775814913673e22
Msun_km = 1.32712440018e20 / c ** 2 / 1e3
rho_c_MeV4 = 1.05 * 859.0 ** 4 / 4
rho_c_J = rho_c_MeV4 / hbarc_MeV_m ** 3 * MeV                   # J/m^3
ell = math.sqrt(3 * c ** 4 / (8 * math.pi * G * rho_c_J))       # m
t_ell_us = ell / c * 1e6
T_P_GeV = math.sqrt(hbar * c ** 5 / G) / GeV
rho_P_J = c ** 7 / (hbar * G ** 2)                              # J/m^3
l_P = math.sqrt(hbar * G / c ** 3)
res["constants"] = {"ell_km": ell / 1e3, "ell_over_c_us": t_ell_us, "rho_c_MeV4": rho_c_MeV4, "rho_c_J_m3": rho_c_J,
                    "T_Planck_GeV": T_P_GeV, "rho_Planck_over_rho_c": rho_P_J / rho_c_J, "l_Planck_m": l_P,
                    "status": "ell, rho_c: fixed inputs (recomputed, 2.2017 km); the rest CODATA from memory"}
assert abs(ell / 1e3 - 2.2017) < 1e-4

# ---------------------------------------------------------------- A. scan
rng = np.random.default_rng(20261211)


LA = np.linspace(-40, 80, 1200001)          # ln a; wide enough for every sampled case (checked: no root at the grid edge)
AA = np.exp(LA)


def roots_H2(xr, xm, k):
    """all roots of F(a) = x/(1+x) - k/a^2 on a wide log grid, with the sign of Hdot there (ell = 1)."""
    la = LA
    aa = AA
    F = lambda a: (xr / a ** 4 + xm / a ** 3) / (1 + xr / a ** 4 + xm / a ** 3) - k / a ** 2
    v = F(aa) * aa ** 2                                           # g(a) - k
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    out = []
    for i in idx:
        a0 = brentq(lambda a: F(a) * a * a, aa[i], aa[i + 1], xtol=1e-15, rtol=1e-14)
        x = xr / a0 ** 4 + xm / a0 ** 3
        Hd = k / a0 ** 2 - 1.5 * (xm / a0 ** 3 + 4.0 / 3.0 * xr / a0 ** 4) / (1 + x) ** 2
        out.append((a0, x, Hd))
    return out


def gmax(xr, xm):
    aa = AA
    x = xr / aa ** 4 + xm / aa ** 3
    gv = aa ** 2 * x / (1 + x)
    i = int(np.argmax(gv))
    return float(gv[i]), float(x[i]), float(xr / aa[i] ** 4 / x[i])


scan = {"n_cases": 0, "n_no_solution": 0, "n_two_roots": 0, "n_other": 0, "n_bounce_plus_turnaround": 0,
        "n_k_above_gmax_but_roots": 0, "n_k_below_gmax_but_no_roots": 0, "max |x_at_gmax - (1+f_r)/2|": 0.0,
        "min x_bounce - (1+f_r)/2": 1e300, "max x_turnaround - (1+f_r)/2": -1e300}
kinds = ["radiation", "dust", "mix"]
for trial in range(3000):
    kind = kinds[trial % 3]
    xr = 0.0 if kind == "dust" else 10 ** rng.uniform(-4, 6)
    xm = 0.0 if kind == "radiation" else 10 ** rng.uniform(-4, 6)
    gm, xg, frg = gmax(xr, xm)
    scan["max |x_at_gmax - (1+f_r)/2|"] = max(scan["max |x_at_gmax - (1+f_r)/2|"], abs(xg - (1 + frg) / 2))
    k = gm * 10 ** rng.uniform(-6, 0.5)                           # both below and above the threshold
    if abs(k / gm - 1) < 1e-3:
        continue
    rts = roots_H2(xr, xm, k)
    scan["n_cases"] += 1
    if len(rts) == 0:
        scan["n_no_solution"] += 1
        if k < gm:
            scan["n_k_below_gmax_but_no_roots"] += 1
    elif len(rts) == 2:
        scan["n_two_roots"] += 1
        if k > gm:
            scan["n_k_above_gmax_but_roots"] += 1
        (a1, x1, hd1), (a2, x2, hd2) = rts
        fr1 = xr / a1 ** 4 / x1
        fr2 = xr / a2 ** 4 / x2
        if hd1 > 0 and hd2 < 0:
            scan["n_bounce_plus_turnaround"] += 1
        scan["min x_bounce - (1+f_r)/2"] = min(scan["min x_bounce - (1+f_r)/2"], x1 - (1 + fr1) / 2)
        scan["max x_turnaround - (1+f_r)/2"] = max(scan["max x_turnaround - (1+f_r)/2"], x2 - (1 + fr2) / 2)
    else:
        scan["n_other"] += 1
scan["status"] = "computed"
scan["reading"] = ("every sampled closed universe either has no real solution (k ell^2 > g_max) or has exactly two roots: "
                   "a bounce (Hdot > 0) at the smaller a and a turnaround (Hdot < 0) at the larger a")
res["A_scan"] = scan
print("A", scan)

# existence thresholds in physical units (derived, checked numerically here)
x_m_min = 1.5 * math.sqrt(3.0)                                   # (2 x_m)^(2/3)/3 > 1  (ell = 1, k = 1)
M_rest_min_km = 3 * math.pi / 4 * x_m_min * ell / 1e3            # M = 2 pi^2 a^3 rho = (3 pi/4) x_m/ell^2
chk = gmax(0.0, x_m_min)[0]
g1, g2 = 61.75, 47.5
T1 = {gg: (30 * rho_c_MeV4 / (math.pi ** 2 * gg)) ** 0.25 for gg in (g1, g2, 106.75)}     # MeV at rho = rho_c
s_of = lambda gg, T_MeV: 2 * math.pi ** 2 / 45 * gg * (T_MeV / hbarc_MeV_m) ** 3              # entropy density, k_B/m^3
S_min = {gg: 2 * math.pi ** 2 * (math.sqrt(2) * ell) ** 3 * s_of(gg, T1[gg]) for gg in (g1, g2)}
res["A_existence_thresholds"] = {
    "dust: minimal total rest mass of a closed universe, (9 sqrt3 pi/8) ell": {"km": M_rest_min_km, "Msun": M_rest_min_km / Msun_km,
                                                                                "in units of ell": M_rest_min_km / (ell / 1e3),
                                                                                "numerical g_max at threshold (must be 1)": chk},
    "radiation: curvature radius at rho = rho_c must exceed sqrt(2) ell": {"km": math.sqrt(2) * ell / 1e3},
    "radiation: minimal total entropy S_min = 2 pi^2 (sqrt2 ell)^3 s(rho_c), k_B": {str(gg): S_min[gg] for gg in S_min},
    "T(rho_c) MeV": {str(gg): T1[gg] for gg in T1},
    "status": "derived here (own), not an anchor; assumes ideal-gas g*",
}
print("A thresholds", res["A_existence_thresholds"])


# ---------------------------------------------------------------- B. ODE through the bounce
def run_ode(xr, xm, k, tag):
    rts = roots_H2(xr, xm, k)
    (ab, xb, hdb), (at, xt, hdt) = rts
    x_of = lambda a: xr / a ** 4 + xm / a ** 3
    H2 = lambda a: x_of(a) / (1 + x_of(a)) - k / a ** 2
    Hd = lambda a: k / a ** 2 - 1.5 * (xm / a ** 3 + 4.0 / 3.0 * xr / a ** 4) / (1 + x_of(a)) ** 2
    a_start = math.sqrt(ab * at)
    y0 = [math.log(a_start), -math.sqrt(H2(a_start))]            # contracting

    def rhs(t, y):
        a = math.exp(y[0])
        return [y[1], Hd(a)]                                      # d ln a/dt = H, dH/dt = Hdot(a)  (no square root: passes H = 0)

    ev = lambda t, y: y[1]
    ev.terminal = True
    ev.direction = 0
    tcur, ycur, events = 0.0, y0, []
    a_all, H_all = [], []
    for _ in range(3):                                            # bounce, turnaround, bounce
        sol = solve_ivp(rhs, [tcur, tcur + 1e9], ycur, method="DOP853", rtol=1e-12, atol=1e-14, events=ev)
        a_all.append(np.exp(sol.y[0]))
        H_all.append(sol.y[1])
        te, ye = sol.t_events[0][0], sol.y_events[0][0]
        a_e = math.exp(ye[0])
        events.append({"t": float(te), "a": a_e, "Hdot": Hd(a_e), "kind": "bounce" if Hd(a_e) > 0 else "turnaround"})
        tcur = te
        ycur = [ye[0], 1e-9 * Hd(a_e) / abs(Hd(a_e))]             # step just past H = 0 in the direction given by Hdot
    aa = np.concatenate(a_all)
    HH = np.concatenate(H_all)
    xs = xr / aa ** 4 + xm / aa ** 3
    cons = np.max(np.abs(HH ** 2 - (xs / (1 + xs) - k / aa ** 2)))
    addot = np.array([Hd(a) for a in aa]) + HH ** 2
    psi = HH ** 2 + k / aa ** 2
    Kl4 = 12 * (addot ** 2 + psi ** 2)
    return {"case": tag, "x_r": xr, "x_m": xm, "k": k, "a_bounce (root)": ab, "x_bounce": xb, "Hdot_bounce": hdb,
            "a_turnaround (root)": at, "events (ODE)": events,
            "max |a_event/a_root - 1|": max(abs(e["a"] / (ab if e["kind"] == "bounce" else at) - 1) for e in events),
            "period (bounce to bounce, units ell/c)": events[2]["t"] - events[0]["t"] if events[0]["kind"] == events[2]["kind"] else None,
            "constraint_violation_max": float(cons), "sup ell^4 K on the run": float(Kl4.max())}


res["B_ode"] = [run_ode(100.0, 0.0, 0.5, "radiation, x_b ~ 4e2"), run_ode(0.0, 100.0, 0.3, "dust"),
                run_ode(50.0, 80.0, 0.7, "mix"), run_ode(1e6, 0.0, 1.0, "radiation, deep de Sitter phase"),
                run_ode(4.4, 0.0, 1.0, "radiation, close to the existence threshold (g_max = 1.049)")]
for r in res["B_ode"]:
    print("B", r)
res["B_status"] = "computed; the ODE uses dH/dt = Hdot(a), so the passage through H = 0 is integrated, not assumed"

# sup ell^4 K over x for w in [0, 1/3] (formula from h1)
xs = np.concatenate([np.linspace(0, 50, 500001), np.geomspace(50, 1e60, 20001)])
supK = {}
for w in (0.0, 1.0 / 6.0, 1.0 / 3.0):
    A_ = xs * (xs - (1 + 3 * w) / 2) / (1 + xs) ** 2
    B_ = xs / (1 + xs)
    supK[f"w={w:.4f}"] = float((12 * (A_ ** 2 + B_ ** 2)).max())
res["B_sup_ell4K_over_all_x"] = {"values": supK, "bound": 24.0, "status": "computed from the derived formula; analytically 24 - ell^4 K > 0 for every finite x (h1)"}

# ---------------------------------------------------------------- C. our universe
H0 = 67.4e3 / Mpc
Om_m = 0.315
T0_K = 2.7255
T0_eV = T0_K * kB / eV
gs0 = 3.909                                                      # 43/11 (photons + neutrinos after e+e- annihilation)
g_b = 28 + 7.0 / 8.0 * 90                                        # Standard Model, all species relativistic
assert abs(g_b - 106.75) < 1e-12
rad_const = math.pi ** 2 / 30
verify_horizon_quote = {"Planck2018+BAO": (0.0007, 0.0019), "DESI DR2+CMB (LCDM+Omega_K)": (0.0023, 0.0011)}
uni = {}
for OmK in (-0.0005, -0.002, -0.01):
    RK0 = c / (H0 * math.sqrt(abs(OmK)))
    # bounce: (curvature radius at bounce)^2 = ell^2 (1+x_b)/x_b ; iterate (x_b is huge, converges at once)
    xb = 1e40
    for _ in range(5):
        RKb = ell * math.sqrt((1 + xb) / xb)
        ratio = RK0 / RKb                                        # a_0/a_b
        Tb_eV = T0_eV * ratio * (gs0 / g_b) ** (1 / 3)
        rho_b_MeV4 = rad_const * g_b * (Tb_eV / 1e6) ** 4
        xb = rho_b_MeV4 / rho_c_MeV4
    rho_b_J = rho_b_MeV4 / hbarc_MeV_m ** 3 * MeV
    # matter at the bounce (dust would be relativistic there; this only shows it is negligible either way)
    rho_m_b_over_rho_b = (Om_m * 3 * H0 ** 2 * c ** 2 / (8 * math.pi * G)) * ratio ** 3 / rho_b_J
    # e-folds of the x > 1 phase
    N_const_g = 0.25 * math.log(xb)
    N_g_step = math.log(Tb_eV / (T1[g1] * 1e6) * (g_b / g1) ** (1 / 3))
    # durations (constant g between the bounce and x = 1): dt = ell du/sqrt(x/(1+x) - y^-2 x_b/(1+x_b)), y = e^u, x = x_b y^-4
    def integrand_v(v):
        u = v * v
        y2 = math.exp(-2 * u)
        x = xb * y2 * y2
        val = -math.expm1(-2 * u) - 1.0 / (1 + x) + y2 / (1 + xb)
        return 2 * v / math.sqrt(val) if val > 0 else 0.0
    t_half, err = quad(integrand_v, 0.0, math.sqrt(N_const_g), limit=400, epsabs=0, epsrel=1e-10)
    t_above_us = 2 * t_half * t_ell_us
    Hdot_b = xb * (xb - 1) / (1 + xb) ** 2                       # ell = 1
    # H_max: maximise ell^2 H^2 over u
    us = np.linspace(0, N_const_g + 3, 2000001)
    xx = xb * np.exp(-4 * us)
    H2 = -np.expm1(-2 * us) - 1.0 / (1 + xx) + np.exp(-2 * us) / (1 + xb)
    iH = int(np.argmax(H2))
    sig = {nm: (mu - OmK) / sd for nm, (mu, sd) in verify_horizon_quote.items()}
    uni[str(OmK)] = {
        "R_K0_m": RK0, "R_K0_Gpc": RK0 / Mpc / 1e3, "R_K0_Gly": RK0 / 9.4607e24,
        "a_0/a_b": ratio, "curvature_radius_at_bounce_km": RKb / 1e3, "curvature_radius_at_bounce_over_ell - 1": 0.5 / xb,
        "3-volume_at_bounce_km3 (2 pi^2 R_Kb^3)": 2 * math.pi ** 2 * (RKb / 1e3) ** 3,
        "g_star_bounce": g_b, "T_bounce_GeV": Tb_eV / 1e9, "T_bounce_over_T_Planck": Tb_eV / 1e9 / T_P_GeV,
        "rho_bounce_GeV4": rho_b_MeV4 / 1e12, "x_bounce = rho_b/rho_c": xb, "rho_bounce_over_rho_Planck": rho_b_J / rho_P_J,
        "rho_bounce_kg_m3": rho_b_J / c ** 2,
        "Hdot>0 at H=0 (x_b > 1)": bool(xb > 1), "rho_matter/rho_radiation at bounce (cold-matter scaling)": rho_m_b_over_rho_b,
        "duration_i_t_core_us = 1/sqrt(Hdot_b)": t_ell_us / math.sqrt(Hdot_b),
        "duration_ii_t_above_rho_c_us": t_above_us,
        "duration_iii_1/H_max_us": t_ell_us / math.sqrt(H2[iH]), "x at H_max": float(xx[iH]), "1 - ell H_max": float(1 - math.sqrt(H2[iH])),
        "efolds_x>1_after_bounce (constant g)": N_const_g, "efolds_x>1_after_bounce (g: 106.75 -> 61.75)": N_g_step,
        "sensitivity": "T_b ~ g*^(-1/3), rho_b ~ g*^(-1/3), T_b ~ |Omega_K|^(-1/2), rho_b ~ Omega_K^(-2)",
        "T_bounce_GeV if g* = 228.75 (MSSM-like count, sensitivity only)": Tb_eV / 1e9 * (g_b / 228.75) ** (1 / 3),
        "data_status_from_repo (verify_horizon/REPORT_RU.md, constraints quoted there from memory)": {
            "sigma_from_Planck2018+BAO (0.0007 +- 0.0019)": sig["Planck2018+BAO"],
            "sigma_from_DESI_DR2+CMB (+0.0023 +- 0.0011)": sig["DESI DR2+CMB (LCDM+Omega_K)"],
            "discussed_in_repo": bool(OmK == -0.002),
        },
        "total_entropy_today_kB (2 pi^2 R_K0^3 s_0)": 2 * math.pi ** 2 * RK0 ** 3 * s_of(gs0, T0_eV / 1e6),
    }
    print("C", OmK, json.dumps(uni[str(OmK)], default=float)[:1500])
res["C_our_universe"] = uni
res["C_inputs_status"] = {"H0, Omega_m, T_CMB, g_s0": "memory (Planck-2018-like, same as repo scripts)", "g* = 106.75": "derived by counting SM degrees of freedom; assumption: no BSM species, no entropy production after the bounce",
                          "Omega_K": "scanned values given by the task; not predicted by the sector"}
# Omega_K at which the bounce becomes Planckian
RK0_TP = ell * (T_P_GeV * 1e9 / T0_eV) * (g_b / gs0) ** (1 / 3)
T_rhoP_GeV = (rho_P_J / (rad_const * g_b) * hbarc_MeV_m ** 3 / MeV) ** 0.25 / 1e3
RK0_rhoP = ell * (T_rhoP_GeV * 1e9 / T0_eV) * (g_b / gs0) ** (1 / 3)
res["C_Planck_threshold"] = {"|Omega_K| below which T_b > T_P": (c / (H0 * RK0_TP)) ** 2,
                             "|Omega_K| below which rho_b > rho_P": (c / (H0 * RK0_rhoP)) ** 2,
                             "status": "computed; a closed universe flatter than this has a trans-Planckian bounce (g* = 106.75 assumed)"}
print("C thr", res["C_Planck_threshold"])

# ---------------------------------------------------------------- D. ring numbers
ring = json.loads((Path(__file__).resolve().parents[2] / "session_2026_12_time_thread" / "universe_ring_model.json").read_text())
a1_over_a0 = (gs0 / g1) ** (1 / 3) * (T0_eV / 1e6) / T1[g1]
f_gw_GH = c / (math.sqrt(2) * ell) / (2 * math.pi) * a1_over_a0
growth_ret = ring["entropy_per_lap"]["growth_per_lap_if_BH_entropy_returns_to_loop"]
S_old = ring["entropy_per_lap"]["S_thermal_kB"]
tol = {}
for OmK in uni:
    S_tot = uni[OmK]["total_entropy_today_kB (2 pi^2 R_K0^3 s_0)"]
    span = math.log(S_tot / S_min[g1])
    Tb = uni[OmK]["T_bounce_GeV"]
    span_future = 3 * math.log(T_P_GeV / Tb)
    tol[OmK] = {"S_total_today_kB": S_tot, "ln(S_total/S_min)": span, "old span ln(S_thermal) (repo)": math.log(S_old),
                "past laps if BH entropy returns (growth 7.8e14, repo)": span / math.log(growth_ret),
                "past laps if exported, delta = 6e-3 (repo)": span / math.log1p(6e-3),
                "past laps if exported, delta implied by the repo's lower figure 1.5e4": span / (math.log(S_old) / 1.5e4),
                "future laps until T_b = T_P, growth 7.8e14": span_future / math.log(growth_ret),
                "future laps until T_b = T_P, delta = 6e-3": span_future / math.log1p(6e-3),
                "T_b of the next bounce if entropy grows by 7.8e14 (GeV)": Tb * growth_ret ** (1 / 3)}
res["D_ring_numbers"] = {
    "T_at_rho_c_MeV (the old T_max)": {"g=61.75": T1[g1], "g=47.5": T1[g2], "status": "computed; on GH this is where H saturates, not the maximal temperature"},
    "old_bounce_duration_us (2 ell/c, GC law, repo)": 2 * t_ell_us,
    "GH_efold_time_us (ell/c)": t_ell_us,
    "horizon_scale_GW_frequency_today_nHz": {"repo (GC, H_max = c/2ell at x = 1/2)": ring["loop_bounce"]["horizon_GW_frequency_today_Hz"] * 1e9,
                                              "GH closed bounce: largest comoving aH, at x = 1 (H = c/(sqrt2 ell))": f_gw_GH * 1e9,
                                              "status": "computed, g = 61.75 at rho_c; amplitude not computed"},
    "Tolman": tol,
    "Tolman_status": "growth factors per lap taken from the ring note (repo); S_total, S_min and the spans computed here; the old count ran down to S = 1 k_B, the GH count stops at S_min below which no closed solution exists",
    "old_laps (repo)": {"BH entropy returns": ring["entropy_per_lap"]["max_past_laps_without_daughters"], "text of the ring note": "2-6 and 1.5e4-4e4"},
}
print("D", json.dumps(res["D_ring_numbers"], default=float)[:2500])

# ---------------------------------------------------------------- E. the same closed universe on tower GC
gc = {}
for OmK in (-0.0005, -0.002, -0.01):
    RK0 = c / (H0 * math.sqrt(abs(OmK)))
    RK1 = RK0 * a1_over_a0                                        # curvature radius when rho = rho_c (g = 61.75)
    eps = (ell / RK1) ** 2                                        # x(1-x) = (ell/R_K)^2 at the bounce -> 1 - x_b = eps (first order)
    gc[str(OmK)] = {"curvature_radius_at_rho_c_m": RK1, "1 - x_bounce (GC)": eps, "T_bounce_MeV (g = 61.75)": T1[g1] * (1 - eps / 4)}
res["E_GC_closed_universe"] = {"values": gc, "formula": "GC: ell^2 H^2 = x(1-x) - (ell/R_K)^2; bounce at x_b = 1 - (ell/R_K)^2 + ...",
                               "status": "computed; GC keeps the bounce at rho_c to 1e-23, on the second sheet of h (branch point at rho_c/2 passed before)"}
print("E", gc)
OUT.write_text(json.dumps(res, indent=1, default=float))
