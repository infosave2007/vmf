#!/usr/bin/env python3
"""B2: AOS-type Kantowski-Sachs interior with the single area scale gamma^2 Delta = ell^2.

Units ell = 1, G = c = 1, physical polymer parameters (gamma absorbed: delta~ = gamma*delta).
Hamiltonian (proper time N = 1, as in Frontier 47):
  H = -1/2 [ (sb^2 + 1) pb/sqrt(pc) + 2 sb sc sqrt(pc) ],  sb = sin(db b)/db, sc = sin(dc c)/dc
AOS (2018) fixes db, dc (Dirac observables) by the area-gap conditions on the transition surface T:
  (i)  4 pi db^2 pc|_T = ell^2      (2-sphere plaquette)
  (ii) 2 pi db dc |pb|_T = ell^2     (x-theta plaquette)
We solve (i),(ii) EXACTLY (no large-m expansion) for each M = R_horizon/2, integrate horizon ->
transition surface -> white-hole horizon, and compute Kretschmann along the whole trajectory.
Also: re-run Frontier 47 part C (its db, dc do NOT satisfy (i),(ii)) and report residuals.
Also: mu_0 scheme (mass-independent dimensionless db = dc = const) bounce curvature vs M.
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

HERE = Path(__file__).resolve().parent
OUT = HERE / "b2_interior_aos_results.json"
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
MSUN_ELL = GM_SUN_KM / ELL_KM


def make_rhs(db, dc):
    def rhs(t, y):
        b, pb, c, pc = y
        sb = math.sin(db * b) / db; cb = math.cos(db * b)
        sc = math.sin(dc * c) / dc; cc = math.cos(dc * c)
        spc = math.sqrt(pc)
        dH_dpb = -0.5 * (sb * sb + 1.0) / spc
        dH_db = -0.5 * (2.0 * sb * cb * pb / spc + 2.0 * cb * sc * spc)
        dH_dpc = -0.5 * (-0.5 * (sb * sb + 1.0) * pb / (pc * spc) + sb * sc / spc)
        dH_dc = -0.5 * (2.0 * sb * cc * spc)
        return np.array([dH_dpb, -dH_db, 2.0 * dH_dpc, -2.0 * dH_dc])
    return rhs


def Hval(y, db, dc):
    b, pb, c, pc = y
    sb = math.sin(db * b) / db; sc = math.sin(dc * c) / dc
    return -0.5 * ((sb * sb + 1.0) * pb / math.sqrt(pc) + 2.0 * sb * sc * math.sqrt(pc))


def horizon_data(M, dc):
    pc = 4.0 * M * M
    sc = M / pc  # c-observable m_c = M (x normalised to Schwarzschild t; physics independent of this)
    if dc * sc >= 1.0:
        return None
    c = math.asin(dc * sc) / dc
    return np.array([0.0, 0.0, c, pc])


def to_transition(M, db, dc):
    y0 = horizon_data(M, dc)
    if y0 is None:
        return None
    rhs = make_rhs(db, dc)

    def ev_T(t, y):  # pc minimum: cos(dc c) = 0
        return math.cos(dc * y[2])
    ev_T.terminal = True; ev_T.direction = -1
    sol = solve_ivp(rhs, (0, 50 * M + 50), y0, method="DOP853", rtol=1e-12, atol=1e-14, events=ev_T)
    if len(sol.t_events[0]) == 0:
        return None
    return sol.t_events[0][0], sol.y_events[0][0]


def residuals(logd, M):
    db, dc = math.exp(logd[0]), math.exp(logd[1])
    r = to_transition(M, db, dc)
    if r is None:
        return [10.0, 10.0]
    _, yT = r
    return [math.log(4 * math.pi * db * db * yT[3]), math.log(2 * math.pi * db * dc * abs(yT[1]))]


def kretschmann_along(sol_t, sol_y, rhs):
    K = []
    for i in range(len(sol_t)):
        y = sol_y[:, i]
        F = rhs(0, y)
        h = 1e-6 / max(1.0, np.linalg.norm(F))
        Fdd = (rhs(0, y + h * F) - rhs(0, y - h * F)) / (2 * h)
        b, pb, c, pc = y
        R = math.sqrt(pc); A = pb / R
        Rd = F[3] / (2 * R); Rdd = Fdd[3] / (2 * R) - F[3] ** 2 / (4 * R**3)
        Ad = F[1] / R - pb * Rd / R**2
        Add = Fdd[1] / R - 2 * F[1] * Rd / R**2 - pb * Rdd / R**2 + 2 * pb * Rd**2 / R**3
        if abs(A) < 1e-6 * R:
            K.append(float("nan")); continue
        K.append(4 * ((Add / A) ** 2 + 2 * (Rdd / R) ** 2 + 2 * (Ad * Rd / (A * R)) ** 2 + ((1 + Rd**2) / R**2) ** 2))
    return np.array(K)


def full_run(M, db, dc):
    y0 = horizon_data(M, dc)
    rhs = make_rhs(db, dc)

    def ev_wh(t, y):  # sin(db b) = 0 again (b = -pi/db): white-hole horizon
        return db * y[0] + math.pi
    ev_wh.terminal = True; ev_wh.direction = -1
    def ev_T(t, y):
        return math.cos(dc * y[2])
    ev_T.direction = -1
    sol = solve_ivp(rhs, (0, 200 * M + 200), y0, method="DOP853", rtol=1e-12, atol=1e-14,
                    events=[ev_wh, ev_T], dense_output=True)
    tend = sol.t[-1]
    tT = sol.t_events[1][0]
    RT_ev = math.sqrt(sol.y_events[1][0][3])
    w = 10.0 * (1.0 + RT_ev)
    ts = np.unique(np.concatenate([np.linspace(0.002 * tend, 0.998 * tend, 6001),
                                   np.linspace(max(0.002 * tend, tT - w), min(0.998 * tend, tT + w), 40001)]))
    ys = sol.sol(ts)
    K = kretschmann_along(ts, ys, rhs)
    R = np.sqrt(ys[3])
    iT = int(np.argmin(R))
    herr = max(abs(Hval(ys[:, i], db, dc)) for i in range(0, len(ts), 50))
    wh = len(sol.t_events[0]) > 0
    tau_T = float(tT)
    R_wh = float(math.sqrt(sol.y_events[0][0][3])) if wh else float("nan")
    # classical Kretschmann at the same R_min for comparison 48 M^2/R^6
    return {
        "R_T_ell": float(R[iT]),
        "R_T_over_M13": float(R[iT] / M ** (1 / 3)),
        "K_max_ell_m4": float(np.nanmax(K)),
        "K_at_T_ell_m4": float(K[iT]),
        "K_classical_at_R_T": float(48 * M * M / R[iT] ** 6),
        "white_hole_horizon_reached": bool(wh),
        "M_WH_over_M_BH": float(R_wh / (2 * M)) if wh else None,
        "tau_horizon_to_WH_ell": float(tend),
        "max_abs_H": float(herr),
        "R_T_event_ell": float(RT_ev),
        "tau_horizon_to_T_ell": tau_T,
    }


rows = []
masses = [1.0e5, 1.0e4, 1000.0, 300.0, 100.0, 30.0, 10.0, 5.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.6, 0.5, 0.4]
prev = None
for M in masses:
    db0 = (1.0 / (math.sqrt(2 * math.pi) * M)) ** (1 / 3)
    dc0 = 0.5 * (1.0 / (4 * math.pi**2 * M)) ** (1 / 3)
    row = {"M_ell": M, "M_Msun": M / MSUN_ELL, "db_largeM_formula": db0, "dc_largeM_formula": dc0}
    guess = [math.log(db0), math.log(dc0)] if prev is None else [prev[0] + math.log(prev[2] / M) / 3, prev[1] + math.log(prev[2] / M) / 2]
    sol, info, ier, msg = fsolve(residuals, guess, args=(M,), full_output=True, xtol=1e-13)
    if not (ier == 1 and max(abs(r) for r in residuals(sol, M)) < 1e-9):
        sol, info, ier, msg = fsolve(residuals, [math.log(db0), math.log(dc0)], args=(M,), full_output=True, xtol=1e-13)
    res = residuals(sol, M)
    ok = ier == 1 and max(abs(r) for r in res) < 1e-9
    row["conditions_solved"] = bool(ok)
    row["condition_residuals_log"] = [float(r) for r in res]
    if ok:
        db, dc = math.exp(sol[0]), math.exp(sol[1])
        row.update({"db_exact": db, "dc_exact": dc, "eps_exterior_sqrt1pdb2_m1": math.sqrt(1 + db * db) - 1})
        row.update(full_run(M, db, dc))
        prev = (sol[0], sol[1], M)
    else:
        row["note"] = "no solution of area-gap conditions: " + str(msg)
    rows.append(row)
    print(json.dumps(row))

# ---- Frontier 47 rerun and its area-gap residuals ----
sys.path.insert(0, str(HERE.parents[2] / "verification"))
sys.dont_write_bytecode = True
import nvg_frontier47_dynamic_bh_interior_bounce_no_monopole_audit as f47  # noqa: E402
f47c = f47.run_part_c_anisotropic_polymer_bounce()
f47_check = []
for r in f47c["rows"]:
    M = r["M_ell_NVG"]
    db = (1.0 / (2.0 * M)) ** (1 / 3); dc = 1.0 / (2.0 * M) ** (1 / 3)
    t = to_transition(M, db, dc)
    yT = t[1] if t else None
    f47_check.append({
        "M_ell": M, "db": db, "dc": dc,
        "4pi_db2_pcT_over_ell2": float(4 * math.pi * db * db * yT[3]) if t else None,
        "2pi_db_dc_pbT_over_ell2": float(2 * math.pi * db * dc * abs(yT[1])) if t else None,
        "F47_K_bounce": r["K_bounce_ell_m4"], "F47_MWH_over_M": r["M_white_hole_ratio_M_WH_over_M"],
        "F47_R_min": r["R_min_ell_NVG"],
    })

# ---- mu_0 scheme: constant dimensionless db = dc = d (needs a new number) ----
mu0 = []
for d in (0.1, 1.0):
    for M in (2.0, 10.0, 100.0, 1000.0):
        try:
            out = full_run(M, d, d)
            mu0.append({"d": d, "M_ell": M, "R_min": out["R_T_ell"], "K_max": out["K_max_ell_m4"],
                        "M_WH_over_M": out["M_WH_over_M_BH"], "eps_ext": math.sqrt(1 + d * d) - 1})
        except Exception as e:  # noqa
            mu0.append({"d": d, "M_ell": M, "error": str(e)})

res = {"aos_exact_rows": rows, "frontier47_rerun_area_gap_check": f47_check,
       "frontier47_summary": {k: v for k, v in f47c.items() if k != "rows"}, "mu0_scheme": mu0}
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps({"f47": f47_check, "mu0": mu0}, indent=1))
