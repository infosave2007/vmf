#!/usr/bin/env python3
"""POST HOC: r=1 with fitted delta0. Marginal numbers over (c_de, delta0), best-fit physics and the complete cycle."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import analyse as A
import d5_cycle as Y
import h1lib as H
import posthoc_delta as P

HERE = Path(__file__).resolve().parent
NAMES = ["delta0", "c_de", "h", "Omega_m", "sigma8", "x_s_over_x0", "w0", "z_cross", "CPL_w0", "CPL_wa", "rho_de_min"]


def job(f):
    m, n = H.mask(f["data"], P.SZ), int(P.SZ.sum())
    ts, ds = np.linspace(0.35, 1.0, 22), np.linspace(0.02, 0.30, 15)
    chi, val = np.empty((22, 15)), np.full((22, 15, len(NAMES)), np.nan)
    for i, t in enumerate(ts):
        J = P.J1(t)
        cov = np.linalg.inv(J[:n][m].T @ J[:n][m])
        sd = np.sqrt(np.diag(J[n:n + 3] @ cov @ J[n:n + 3].T))
        for j, d in enumerate(ds):
            chi[i, j], _, der = P.inner(t, d, m)
            if chi[i, j] > f["chi2"] + 25:
                continue
            c = t * np.polyval(P.C, d)
            L = H.late(der[1], der[0], c, 1.0, d, 301)
            z = A.crossing(L)
            q0, qa, _ = A.cpl_equivalent(L)
            val[i, j] = [d, c, der[0], der[1], der[2], L["s"], A.w_of(L)[-1], np.nan if z is None else z, q0, qa, L["rho_de"].min()]
    w = np.where(np.isfinite(val[..., 0]), np.exp(-0.5 * (chi - chi.min())) * np.polyval(P.C, ds)[None], 0)
    rng = np.random.default_rng(2)
    k = rng.choice(w.size, 60000, p=(w / w.sum()).ravel())
    smp = val.reshape(-1, len(NAMES))[k].copy()
    smp[:, 2:5] += rng.normal(size=(len(k), 3)) * sd
    # spread the grid cells
    smp[:, 0] += rng.uniform(-0.5, 0.5, len(k)) * (ds[1] - ds[0])
    out = {"data": f["data"], "marginal_16_50_84": {q: [float(x) for x in np.nanquantile(smp[:, i], [0.16, 0.5, 0.84])] for i, q in enumerate(NAMES)}}
    L = {**H.late(f["Omega_m"], f["h"], f["c_de"], 1.0, f["delta0"], 1401), "d": f["delta0"]}
    out["best_fit_physics"] = A.physics(L)
    out["cycle"] = Y.cycle(f["Omega_m"], f["h"], f["c_de"], 1.0, f["delta0"])
    return out


if __name__ == "__main__":
    fits = json.loads((HERE / "posthoc_delta.json").read_text())["fits"]
    with Pool(2, P.init) as pool:
        rows = pool.map(job, fits, chunksize=1)
    (HERE / "posthoc_predict.json").write_text(json.dumps({"label": "post hoc", "rows": rows}, indent=1))
    for r in rows:
        print(r["data"], {k: [round(x, 3) for x in v] for k, v in r["marginal_16_50_84"].items()}, "phase", r["cycle"]["phase_return_error"])
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["best_fit_physics"].items()})
