#!/usr/bin/env python3
"""POST HOC, two exact grids:
A. r=1, delta0 in [0.003,0.08] (log), c_de: where does the preference for delta0>0 end?
B. delta0=0.04, r free in [0.3,1.8], c_de: is r=1 special at the preferred delta0?
"""
import json, math, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

import h1lib as H
import surrogate as S
from run_grid import JPTS, R as R0, bary, cheb, cmax, cms, ev

HERE = Path(__file__).resolve().parent
LO, HI = math.log(0.003), math.log(0.08)
GR = {"A": (cheb(6, 0.3, 1.0), cheb(6, LO, HI)), "B": (cheb(6, 0.3, 1.0), cheb(7, 0.3, 1.8))}


def dark(kind, y):
    return (1.0, math.exp(y)) if kind == "A" else (y, 0.04)


def coef():
    f = H.WORK / "cm_small.json"
    if not f.exists():
        out = {}
        for k in "AB":
            ys = np.linspace(GR[k][1][0], GR[k][1][-1], 4)
            with Pool(2) as p:
                c = p.map(cmax, [dark(k, y) for y in ys])
            out[k] = np.polyfit(ys, c, 2).tolist()
            print(k, ys, c, flush=True)
        f.write_text(json.dumps(out))
    return json.loads(f.read_text())


def init():
    global SZ, G, C, J1
    SZ, C = H.setup(), coef()
    G = {k: np.array([[S.load(tuple(H.CEN), t * np.polyval(C[k], y), *dark(k, y)) for y in Y] for t in T]) for k, (T, Y) in GR.items()}
    C1, WX = cms()[1.0], S.data_part(SZ)
    J = np.array([S.jac_at(t * float(bary(R0, r) @ C1), r, 1.0, SZ, WX) for t, r in JPTS])
    Jp = np.einsum("ij,jkl->ikl", np.linalg.inv(np.array([[1, t, r] for t, r in JPTS])), J)
    J1 = lambda t: Jp[0] + t * Jp[1] + Jp[2]


def vec(k, t, y):
    T, Y = GR[k]
    return np.einsum("ij,ijk->k", np.outer(bary(T, t), bary(Y, y)), G[k])


def inner(k, t, y, m):
    n = int(SZ.sum())
    v, J = vec(k, t, y), J1(t)
    a, b = J[:n][m], v[:n][m]
    dq = -np.linalg.solve(a.T @ a, a.T @ b)
    e = b + a @ dq
    return float(e @ e), dq


def job(a):
    k, combo = a
    m, n = H.mask(combo, SZ), int(SZ.sum())
    T, Y = GR[k]
    ts, ys = np.linspace(T[0], T[-1], 36), np.linspace(Y[0], Y[-1], 36)
    g = np.array([[inner(k, t, y, m)[0] for y in ys] for t in ts])
    ft, fy = np.linspace(T[0], T[-1], 500), np.linspace(Y[0], Y[-1], 501)
    F = RectBivariateSpline(ts, ys, g)(ft, fy)
    i, j = np.unravel_index(F.argmin(), F.shape)
    prof, t, y = F.min(axis=0), ft[i], fy[j]
    q, hist, best = H.CEN + inner(k, t, y, m)[1], [], None
    for _ in range(4):
        c, (r, d) = t * np.polyval(C[k], y), dark(k, y)
        v, der = H.exact(q, c, r, d)
        chi = float(v[m] @ v[m]); hist.append(chi)
        if best is None or chi < best[0]:
            best = (chi, c, r, d, der)
        e = 1e-3
        A = np.column_stack([J1(t)[:n], (vec(k, t + e, y) - vec(k, t - e, y))[:n] / 2 / e, (vec(k, t, y + e) - vec(k, t, y - e))[:n] / 2 / e])[m]
        s = -np.linalg.solve(A.T @ A, A.T @ v[m])
        if np.linalg.norm(A @ s)**2 < 0.03:
            break
        q, t, y = q + s[:7], float(np.clip(t + s[7], .25, 1.05)), float(np.clip(y + s[8], Y[0], Y[-1]))
    chi, c, r, d, der = best
    val = lambda z: float(math.exp(z)) if k == "A" else float(z)  # noqa: E731
    lev = lambda x: [val(fy[prof <= prof.min() + x].min()), val(fy[prof <= prof.min() + x].max())]  # noqa: E731
    return {"grid": k, "data": combo, "chi2": chi, "exact_history": hist, "surrogate_min": float(prof.min()), "r": r, "delta0": d, "c_de": c, "h": der[0], "Omega_m": der[1],
            "sigma8": der[2], "x_s_over_x0": der[3], "V_freeze_over_x0": der[4], "interval_1sigma": lev(1), "interval_2sigma": lev(4),
            "axis": [val(z) for z in fy[::25]], "dchi2": (prof - prof.min())[::25].round(2).tolist()}


if __name__ == "__main__":
    C = coef()
    jobs = [(tuple(H.CEN), t * np.polyval(C[k], y), *dark(k, y), False) for k in "AB" for y in GR[k][1] for t in GR[k][0]]
    t0 = time.time()
    with Pool(2, H.setup) as pool:
        for i, (ok, dt) in enumerate(pool.imap(ev, jobs)):
            if ok is not True:
                print(i, ok, flush=True)
    print("grid", len(jobs), time.time() - t0, flush=True)
    with Pool(2, init) as pool:
        rows = pool.map(job, [(k, c) for k in "AB" for c in H.COMBOS], chunksize=1)
    (HERE / "posthoc_small.json").write_text(json.dumps({"label": "post hoc", "fits": rows}, indent=1))
    for r in rows:
        print(r["grid"], r["data"], round(r["chi2"], 2), np.round(r["exact_history"], 2), "sur", round(r["surrogate_min"], 2), "r", round(r["r"], 3), "d0", round(r["delta0"], 4),
              "1s", np.round(r["interval_1sigma"], 4), "2s", np.round(r["interval_2sigma"], 4), "c", round(r["c_de"], 3), "s", round(r["x_s_over_x0"], 2), "\n    ", list(zip(np.round(r["axis"], 4), r["dchi2"])))
