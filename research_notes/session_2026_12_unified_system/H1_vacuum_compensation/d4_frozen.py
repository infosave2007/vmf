#!/usr/bin/env python3
"""D4: constant V, frozen field, r=1: 3H^2=rho_m+rho_r+V exp(-3H^2/x_s), delta0 the only extra number."""
import json, math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

import h1lib as H
import surrogate as S
from analyse import physics
from run_grid import D4, bary

HERE = Path(__file__).resolve().parent


def init():
    global SZ, G, JA, JL
    SZ = H.setup()
    WX = S.data_part(SZ)
    G = np.array([S.load(tuple(H.CEN), 0.0, 1.0 if d > 0 else 0.0, max(d, 0.3) if d == 0 else d) for d in D4])
    JA, JL = S.jac_at(0.0, 1.0, 0.2, SZ, WX), S.jac_at(0, 0, 0, SZ, WX, True)


def sur(d, m):
    n = int(SZ.sum())
    v = bary(D4, d) @ G
    J = JL + (JA - JL) * d / 0.2 if d < 0.2 else JA
    a, b = J[:n][m], v[:n][m]
    dq = -np.linalg.solve(a.T @ a, a.T @ b)
    res = b + a @ dq
    return float(res @ res), dq


def exact_min(d, m, q):
    """Two Gauss-Newton steps in the 7 standard parameters at fixed delta0."""
    n, best = int(SZ.sum()), None
    J = (JL + (JA - JL) * d / 0.2 if d < 0.2 else JA)[:n][m]
    for _ in range(3):
        v, der = H.exact(q, 0.0, 1.0, d)
        chi = float(v[m] @ v[m])
        if best is None or chi < best[0]:
            best = (chi, q.copy(), der)
        step = -np.linalg.solve(J.T @ J, J.T @ v[m])
        if np.linalg.norm(J @ step)**2 < 0.05:
            break
        q = q + step
    return best


def job(combo):
    m = H.mask(combo, SZ)
    ds = np.concatenate([[0], np.geomspace(0.002, 2.1, 80)])
    chi = np.array([sur(d, m)[0] for d in ds])
    fits = json.loads((HERE / "fits.json").read_text())["fits"]
    base = next(f["chi2"] for f in fits if f["model"] == "lcdm" and f["data"] == combo)
    y = chi - chi.min()
    ok = ds[y <= 3.84]
    out = {"data": combo, "chi2_lcdm": base, "delta0_best_surrogate": float(ds[chi.argmin()]), "surrogate_dchi2_best_minus_0": float(chi.min() - chi[0]),
           "delta0_upper_dchi2_3.84": float(ok.max()), "profile": [[float(d), round(float(c - chi[0]), 3)] for d, c in zip(ds[::4], chi[::4])], "exact": []}
    for d in sorted({0.05, 0.3, 0.5, 1.0, *([round(float(ds[chi.argmin()]), 3)] if chi.argmin() else [])}):
        c, q, der = exact_min(d, m, H.CEN + sur(d, m)[1])
        L = {**H.late(der[1], der[0], 0.0, 1.0, d, 701), "d": d}
        p = physics(L)
        out["exact"].append({"delta0": d, "chi2": c, "dchi2_vs_LCDM": c - base, "h": der[0], "Omega_m": der[1], "sigma8": der[2], "x_s_over_x0": der[3],
                             "V_over_x0": der[4], "w0": p["w0"], "CPL_equivalent_w0": p["CPL_equivalent_w0"], "CPL_equivalent_wa": p["CPL_equivalent_wa"], "age_Gyr": p["age_Gyr"]})
    return out


if __name__ == "__main__":
    with Pool(2, init) as pool:
        rows = pool.map(job, H.COMBOS, chunksize=1)
    # distance of the law from PEDE at Omega_m=0.3: Omega_de(z)/Omega_de(0)
    z = np.array([0.25, 0.5, 1, 2, 3])
    pede = 1 - np.tanh(np.log10(1 + z))
    comp = {"z": z.tolist(), "PEDE": pede.round(4).tolist()}
    for d in (0.3, 0.5, 1.0, 2.0):
        L = H.late(0.3, 0.7, 0.0, 1.0, d, 1401)
        comp[f"delta0={d}"] = (np.interp(-np.log1p(z), L["N"], L["rho_de"]) / L["rho_de"][-1]).round(4).tolist()
    (HERE / "d4_frozen.json").write_text(json.dumps({"fits": rows, "rho_de_ratio_vs_PEDE_Om0.3": comp}, indent=1))
    for r in rows:
        print(r["data"], r["delta0_best_surrogate"], r["delta0_upper_dchi2_3.84"], [(e["delta0"], round(e["dchi2_vs_LCDM"], 2), round(100 * e["h"], 2)) for e in r["exact"]])
    print(comp)
