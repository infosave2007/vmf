#!/usr/bin/env python3
"""POST HOC (after the rule was applied): r=1 with delta0 as a second fitted number, delta0 in [0.02,0.3].

Exact grid, surrogate minimum in (c_de, delta0), exact Gauss-Newton check, profile of delta0.
Also: one common delta0 for all combinations, and the free-r minimum at delta0=0.1 from fits_more.json.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

import h1lib as H
import surrogate as S
from run_grid import JPTS, R, bary, cheb, cmax, cms, ev

HERE = Path(__file__).resolve().parent
T, D = cheb(7, 0.35, 1.0), cheb(7, 0.02, 0.30)


def cmd():
    f = H.WORK / "cm_delta.json"
    if not f.exists():
        ds = [0.02, 0.1, 0.2, 0.3]
        with Pool(2) as p:
            c = p.map(cmax, [(1.0, d) for d in ds])
        f.write_text(json.dumps(np.polyfit(ds, c, 3).tolist()))
        print("cm(delta0) at r=1", ds, c, flush=True)
    return json.loads(f.read_text())


def init():
    global SZ, G, C, J1
    SZ, C = H.setup(), cmd()
    G = np.array([[S.load(tuple(H.CEN), t * np.polyval(C, d), 1.0, d) for d in D] for t in T])
    C1, WX = cms()[1.0], S.data_part(SZ)
    J = np.array([S.jac_at(t * float(bary(R, r) @ C1), r, 1.0, SZ, WX) for t, r in JPTS])
    Jp = np.einsum("ij,jkl->ikl", np.linalg.inv(np.array([[1, t, r] for t, r in JPTS])), J)
    J1 = lambda t: Jp[0] + t * Jp[1] + Jp[2]


def vec(t, d):
    return np.einsum("ij,ijk->k", np.outer(bary(T, t), bary(D, d)), G)


def inner(t, d, m):
    n = int(SZ.sum())
    v, J = vec(t, d), J1(t)
    a, b = J[:n][m], v[:n][m]
    dq = -np.linalg.solve(a.T @ a, a.T @ b)
    e = b + a @ dq
    return float(e @ e), dq, v[n:] + J[n:] @ dq


def job(combo):
    m, n = H.mask(combo, SZ), int(SZ.sum())
    ts, ds = np.linspace(0.35, 1, 40), np.linspace(0.02, 0.3, 40)
    g = np.array([[inner(t, d, m)[0] for d in ds] for t in ts])
    ft, fd = np.linspace(0.35, 1, 600), np.linspace(0.02, 0.3, 561)
    F = RectBivariateSpline(ts, ds, g)(ft, fd)
    i, j = np.unravel_index(F.argmin(), F.shape)
    prof = F.min(axis=0)
    t, d = ft[i], fd[j]
    q, hist, best = H.CEN + inner(t, d, m)[1], [], None
    for _ in range(4):
        c = t * np.polyval(C, d)
        v, der = H.exact(q, c, 1.0, d)
        chi = float(v[m] @ v[m]); hist.append(chi)
        if best is None or chi < best[0]:
            best = (chi, q.copy(), c, d, der, v)
        e = 1e-3
        A = np.column_stack([J1(t)[:n], (vec(t + e, d) - vec(t - e, d))[:n] / 2 / e, (vec(t, d + e) - vec(t, d - e))[:n] / 2 / e])[m]
        s = -np.linalg.solve(A.T @ A, A.T @ v[m])
        if np.linalg.norm(A @ s)**2 < 0.03:
            break
        q, t, d = q + s[:7], float(np.clip(t + s[7], .3, 1.05)), float(np.clip(d + s[8], .01, .32))
    chi, q, c, d, der, v = best
    ok = fd[prof <= prof.min() + 1]
    ok2 = fd[prof <= prof.min() + 4]
    return {"data": combo, "chi2": chi, "exact_history": hist, "surrogate_min": float(prof.min()), "delta0": d, "c_de": c, "h": der[0], "Omega_m": der[1], "sigma8": der[2],
            "x_s_over_x0": der[3], "V_freeze_over_x0": der[4], "delta0_1sigma": [float(ok.min()), float(ok.max())], "delta0_2sigma": [float(ok2.min()), float(ok2.max())],
            **{k: float(x) for k, x in zip(H.mc.NAMES[:7], q)}, "chi2_parts": H.parts(v, combo, SZ),
            "delta0_grid": fd[::20].round(4).tolist(), "dchi2": (prof - prof.min())[::20].round(3).tolist()}


if __name__ == "__main__":
    C = cmd()
    jobs = [(tuple(H.CEN), t * np.polyval(C, d), 1.0, d, False) for d in D for t in T]
    t0 = time.time()
    with Pool(2, H.setup) as pool:
        for i, (ok, dt) in enumerate(pool.imap(ev, jobs)):
            if ok is not True:
                print(i, ok, flush=True)
    print("grid", time.time() - t0, flush=True)
    with Pool(2, init) as pool:
        rows = pool.map(job, H.COMBOS, chunksize=1)
    lc = {f["data"]: f["chi2"] for f in json.loads((HERE / "fits.json").read_text())["fits"] if f["model"] == "lcdm"}
    total = np.max([r["dchi2"] for r in rows], axis=0)
    j = int(total.argmin())
    for r in rows:
        r["dchi2_vs_LCDM"] = r["chi2"] - lc[r["data"]]
        r["dAIC_vs_LCDM_two_extra"] = r["dchi2_vs_LCDM"] + 4
        print(r["data"], round(r["chi2"], 2), np.round(r["exact_history"], 2), "sur", round(r["surrogate_min"], 2), "d0", round(r["delta0"], 3), r["delta0_1sigma"], r["delta0_2sigma"], "c", round(r["c_de"], 3), "h", round(r["h"], 4), "dLCDM", round(r["dchi2_vs_LCDM"], 2))
    print("common delta0", rows[0]["delta0_grid"][j], "worst dchi2", total[j])
    (HERE / "posthoc_delta.json").write_text(json.dumps({"label": "post hoc", "fits": rows, "common_delta0": rows[0]["delta0_grid"][j], "worst_dchi2_at_common": float(total[j])}, indent=1))
