#!/usr/bin/env python3
"""D2-D6 numbers from fits.json (exact minima) and the surrogate (profiles, errors).

Writes profiles.json (profile of r), physics.json (best-fit properties), predictions.json.
"""
import json, math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar

import h1lib as H
import surrogate as S
from run_grid import D0

HERE = Path(__file__).resolve().parent
TMIN = 0.55  # local grid of run_local.py
RS = np.linspace(0.5, 1.1, 49)


def init():
    global SZ
    SZ = H.setup()


def profile(a):
    """chi2(r) minimised over c_de and the standard parameters (surrogate)."""
    d, combo = a
    s, m = S.Sur(d, SZ, local=True), H.mask(combo, SZ)
    chi, cs = [], []
    for r in RS:
        ts = np.linspace(TMIN, 1, 29)
        v = np.array([s.best_q(t, r, m)[0] for t in ts])
        i = int(np.nanargmin(v))
        o = minimize_scalar(lambda t: s.best_q(t, r, m)[0], bounds=(ts[max(i - 1, 0)], ts[min(i + 1, 28)]), method="bounded", options={"xatol": 1e-4})
        chi.append(o.fun if o.fun < v[i] else v[i])
        cs.append((o.x if o.fun < v[i] else ts[i]) * s.cm(r))
    chi = np.array(chi)
    f = CubicSpline(RS, chi)
    fine = np.linspace(0.5, 1.1, 2401)
    y = f(fine) - f(fine).min()

    def interval(level):
        ok = fine[y <= level]
        return [float(ok.min()), float(ok.max())]
    return {"delta0": d, "data": combo, "r_best": float(fine[y.argmin()]), "r_1sigma": interval(1), "r_2sigma": interval(4),
            "chi2_min": float(f(fine).min()), "r": RS[::2].tolist(), "dchi2": (chi - f(fine).min())[::2].round(3).tolist(), "c_de": np.array(cs)[::2].round(3).tolist()}


def residual_vacuum(a):
    """Post hoc: profile of V_early=V_freeze-2 delta0 x_s=V_freeze(1-r), the density left at early times, and of its ratio to rho_de today."""
    from scipy.interpolate import RectBivariateSpline
    d, combo = a
    s, m = S.Sur(d, SZ, local=True), H.mask(combo, SZ)
    ts, rs = np.linspace(TMIN, 1, 36), np.linspace(0.5, 1.1, 46)
    chi, V, D = (np.empty((36, 46)) for _ in range(3))
    for i, t in enumerate(ts):
        for j, r in enumerate(rs):
            c, _, der, _ = s.best_q(t, r, m)
            chi[i, j], V[i, j], D[i, j] = c, der[4] * (1 - r), der[4] * (1 - r) / (1 - der[1])
    ft, fr = np.linspace(TMIN, 1, 700), np.linspace(0.5, 1.1, 900)
    C, out = RectBivariateSpline(ts, rs, chi)(ft, fr), {"delta0": d, "data": combo}
    for n, q in (("V_early_over_x0", V), ("V_early_over_rho_de_today", D)):
        Q = RectBivariateSpline(ts, rs, q)(ft, fr)
        i = C.argmin()
        out[n] = {"best": float(Q.flat[i]), "1sigma": [float(Q[C < C.min() + 1].min()), float(Q[C < C.min() + 1].max())],
                  "2sigma": [float(Q[C < C.min() + 4].min()), float(Q[C < C.min() + 4].max())]}
    return out


def w_of(L):
    return -1 - L["drho"] / (3 * L["rho_de"])


def crossing(L):
    """Latest redshift where rho_de is stationary, i.e. w=-1."""
    g = L["drho"]
    i = np.nonzero(g[1:-1] * g[2:] < 0)[0]
    i = [k for k in i if L["N"][k + 1] > -1.6]
    if not i:
        return None
    k = i[-1] + 1
    N = L["N"][k] - g[k] * (L["N"][k + 1] - L["N"][k]) / (g[k + 1] - g[k])
    return math.expm1(-N)


def cpl_equivalent(L):
    """CPL (w0, wa) with the same Omega_m that best follows H(z) and D_M(z) at 0.1<z<2.3."""
    z = np.linspace(0, 2.4, 241)
    E = np.sqrt(np.interp(-np.log1p(z), L["N"], L["x"]))
    fl = L["om"] * (1 + z)**3 + L["omega_r"] * (1 + z)**4
    ode = 1 - L["om"] - L["omega_r"]
    cum = lambda e: np.concatenate([[0], np.cumsum(0.5 * (1 / e[1:] + 1 / e[:-1]) * np.diff(z))])  # noqa: E731
    D = cum(E)

    def res(p):
        a = 1 / (1 + z)
        e = np.sqrt(fl + ode * a**(-3 * (1 + p[0] + p[1])) * np.exp(-3 * p[1] * (1 - a)))
        return np.concatenate([(e / E - 1)[10::10], (cum(e) / np.where(D > 0, D, 1) - 1)[10::10]])
    o = least_squares(res, [-0.9, -0.3])
    return float(o.x[0]), float(o.x[1]), float(np.abs(res(o.x)).max())


def physics(L):
    N, rho, x = L["N"], L["rho_de"], L["x"]
    age = np.trapezoid(1 / np.sqrt(x), N) + 0.5 * math.exp(2 * -7) / math.sqrt(L["omega_r"] + L["om"] * math.exp(-7))
    i = int(rho.argmin())
    neg = N[rho < -1e-6]
    w0, wa, dev = cpl_equivalent(L)
    d = L["d"]
    dens = {f"rho_de_z{z}": float(np.interp(-math.log1p(z), N, rho)) for z in (0, 0.5, 1, 2, 3, 10)}
    return {"w0": float(w_of(L)[-1]), "w_z0.5": float(np.interp(-math.log(1.5), N, w_of(L))), "z_cross": crossing(L), "CPL_equivalent_w0": w0, "CPL_equivalent_wa": wa, "CPL_max_misfit": dev,
            "rho_de_min_over_rhocrit0": float(rho[i]), "z_of_min": math.expm1(-N[i]), "rho_de_negative_above_z": math.expm1(-neg.max()) if len(neg) else None,
            "rho_de_min_over_total_there": float(rho[i] / x[i]), **dens,
            "d3H2_drho_today": 1 / (1 + 2 * d * math.exp(-1 / L["s"])), "age_Gyr": float(age * H.v8.HUBBLE_GYR / (100 * L["h"])), "phi_today": float(L["phi"][-1]),
            "V_today_over_V_freeze": float(L["V"][-1] / L["Vf"]), "r_today": float(2 * d * L["s"] / L["V"][-1])}


def prediction(a):
    """r=1: marginal means and errors, flat prior in c_de, Gaussian in the 7 standard parameters."""
    d, combo = a
    s, m = S.Sur(d, SZ, local=True), H.mask(combo, SZ)
    rng = np.random.default_rng(1)
    ts = np.linspace(TMIN, 1, 61)
    rows, chi = [], []
    for t in ts:
        c2, dq, der, cov = s.best_q(t, 1.0, m)
        J = s.jac(t, 1.0)[s.nv:]
        lg = 0.5 * np.linalg.slogdet(cov)[1]
        chi.append(c2 - 2 * lg)
        try:
            L = H.late(der[1], der[0], t * s.cm(1.0), 1.0, d, 301)
            z = crossing(L)
            q0, qa, _ = cpl_equivalent(L)
            rows.append([t * s.cm(1.0), der[0], der[1], der[2], der[3], w_of(L)[-1], z if z is not None else np.nan, q0, qa, *np.sqrt(np.diag(J @ cov @ J.T))[:4]])
        except Exception:
            rows.append([np.nan] * 13)
    chi, rows = np.array(chi), np.array(rows)
    fine = np.linspace(TMIN, 1, 2001)
    p = np.exp(-0.5 * (CubicSpline(ts, chi)(fine) - chi.min()))
    p /= p.sum()
    pick = rng.choice(fine, 40000, p=p)
    out = {"delta0": d, "data": combo}
    names = ["c_de", "h", "Omega_m", "sigma8", "x_s_over_x0", "w0", "z_cross", "CPL_w0", "CPL_wa"]
    good = np.isfinite(rows[:, 1])
    for i, n in enumerate(names):
        g = good & np.isfinite(rows[:, i])
        mean = np.interp(pick, ts[g], rows[g, i])
        sd = np.interp(pick, ts[good], rows[good, 9 + i - 1]) if 1 <= i <= 4 else 0
        smp = mean + sd * rng.normal(size=len(pick))
        out[n] = [float(v) for v in np.quantile(smp, [0.16, 0.5, 0.84])]
    zc = np.interp(pick, ts[good], np.isfinite(rows[good, 6]).astype(float))
    out["fraction_with_crossing"] = float(zc.mean())
    return out


if __name__ == "__main__":
    fits = json.loads((HERE / "fits.json").read_text())["fits"]
    jobs = [(d, c) for d in D0 for c in H.COMBOS]
    with Pool(2, init) as pool:
        prof = pool.map(profile, jobs, chunksize=1)
        pred = pool.map(prediction, jobs, chunksize=1)
        early = pool.map(residual_vacuum, jobs, chunksize=1)
    (HERE / "profiles.json").write_text(json.dumps(prof))
    (HERE / "posthoc_early_vacuum.json").write_text(json.dumps(early, indent=1))
    (HERE / "predictions.json").write_text(json.dumps(pred, indent=1))
    ph = []
    for f in fits:
        if f["model"] == "lcdm":
            continue
        L = {**H.late(f["Omega_m"], f["h"], f["c_de"], f["r"], f["delta0"], 1401), "d": f["delta0"]}
        ph.append({"model": f["model"], "delta0": f["delta0"], "data": f["data"], **physics(L)})
    (HERE / "physics.json").write_text(json.dumps(ph, indent=1))
