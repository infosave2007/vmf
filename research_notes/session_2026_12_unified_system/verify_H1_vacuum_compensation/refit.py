#!/usr/bin/env python3
"""Own minima. r=1: exact scan over the whole range of c_de (all local minima kept), then Gauss-Newton with exact CLASS vectors.
free r: Gauss-Newton from r=0.85 (any exact value is an upper bound of the free minimum), dark derivatives by exact finite differences. LCDM: the same.
usage: refit.py [workers] [delta0 list]
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import vlib as V

HERE = Path(__file__).resolve().parent
Q0 = np.array([1.0391, 0.02236, 0.1200, 0.9650, 1.8820, 0.0560, 1.0002])
SG = np.array([0.0003, 0.00014, 0.0009, 0.0038, 0.011, 0.0065, 0.0023])
EPS = 0.6
STARTS = (0.85,)


def ev(a):
    q, c, r, d = a
    try:
        V.exact(q, c, r, d)
        return None
    except Exception as e:  # noqa: BLE001
        return str(e)[:100]


def run(jobs, w):
    with Pool(w, V.prepare) as p:
        return p.map(ev, jobs, chunksize=1)


def std_jobs(c, r, d):
    out = []
    for i in range(7):
        for s in (-EPS, EPS):
            q = Q0.copy(); q[i] += s * SG[i]
            out.append((q, c, r, d))
    return out


def std_jac(c, r, d):
    v = [V.exact(*j)[0] for j in std_jobs(c, r, d)]
    return np.column_stack([(v[2 * i + 1] - v[2 * i]) / (2 * EPS * SG[i]) for i in range(7)])


def cmax(d, r=1.0):
    c = 0.0
    for step in (0.4, 0.1, 0.05):
        while True:
            try:
                if V.solve_h(Q0, c + step, d, r) < 0.55:
                    break
            except ValueError:
                break
            c += step
    return c


def gn(q, c, r, d, J, m, dark, it=6, span=None):
    """dark: list of 'c','r'. J standard columns. Levenberg damping if chi2 grows."""
    best, hist, lam = None, [], 0.0
    x = np.array([*q, c, r if r is not None else 0.0])
    for _ in range(it):
        q, c, r_ = x[:7], x[7], (x[8] if d is not None else None)
        try:
            v, der = V.exact(q, c, r_, d)
        except ValueError:
            x = 0.5 * (x + best[1]); continue
        chi = float(v[m] @ v[m]); hist.append(round(chi, 3))
        if best is not None and chi > best[0]:
            if chi - best[0] < 0.05:
                break
            x = 0.5 * (x + best[1]); continue
        best = (chi, x.copy(), der)
        cols, idx = [J], list(range(7))
        if "c" in dark:
            e = 0.01; cols.append(((V.exact(q, c + e, r_, d)[0] - v) / e)[:, None]); idx.append(7)
        if "r" in dark:
            e = 0.01; cols.append(((V.exact(q, c, r_ + e, d)[0] - v) / e)[:, None]); idx.append(8)
        A = np.hstack(cols)[m]
        s = -np.linalg.solve(A.T @ A, A.T @ v[m])
        gain = float(np.sum((A @ s)**2))
        if gain < 0.08:
            break
        k = min(1.0, 0.35 / max(abs(s[7:]).max() if len(s) > 7 else 0, 1e-9))
        x = x.copy(); x[idx] += k * s
        x[7] = max(x[7], 0.011) if "c" in dark else x[7]
    return {"chi2": best[0], "history": hist, "gain_left": gain, "q": best[1][:7].tolist(), "c_de": best[1][7], "r": best[1][8],
            "h": best[2][0], "Omega_m": best[2][1], "sigma8": best[2][2], "x_s": best[2][3], "V_freeze": best[2][4], "D2": best[2][5], "age": best[2][6]}


def task(a):
    kind, d, combo, C = a
    m = V.mask(combo, V.sizes())
    if kind == "lcdm":
        return {"model": "lcdm", "delta0": None, "data": combo, **gn(Q0, 0.0, None, None, std_jac(0, None, None), m, [])}
    J = std_jac(0.6 * C[-1], 1.0, d)
    if kind == "r1":
        chi, dqs, S = [], [], np.array([V.exact(Q0, c, 1.0, d)[0] for c in C])
        A = J[m]; P = np.linalg.solve(A.T @ A, A.T)
        sp = CubicSpline(C, S)
        cc = np.linspace(C[0], C[-1], 401)
        for c in cc:
            b = sp(c)[m]; dq = -P @ b
            chi.append(float(np.sum((b + A @ dq)**2))); dqs.append(dq)
        chi = np.array(chi)
        loc = [i for i in range(401) if (i == 0 or chi[i] <= chi[i - 1]) and (i == 400 or chi[i] <= chi[i + 1])]
        res = [gn(Q0 + dqs[i], max(cc[i], 0.011), 1.0, d, J, m, ["c"]) for i in sorted(loc, key=lambda i: chi[i])[:2]]
        best = min(res, key=lambda z: z["chi2"])
        return {"model": "r1", "delta0": d, "data": combo, "scan_c": C, "scan_chi2": [round(float(np.interp(c, cc, chi)), 2) for c in C],
                "local_minima": [[float(cc[i]), round(float(chi[i]), 2)] for i in loc], "all": [[z["c_de"], z["chi2"]] for z in res], **best}
    res = [gn(Q0, 0.55 * C[-1], r0, d, J, m, ["c", "r"], it=8) for r0 in STARTS]
    best = min(res, key=lambda z: z["chi2"])
    return {"model": "free", "delta0": d, "data": combo, "all": [[z["r"], z["c_de"], z["chi2"]] for z in res], **best}


if __name__ == "__main__":
    w = int(sys.argv[1]); D0 = [float(x) for x in sys.argv[2].split(",")]; kinds = sys.argv[3].split(",") if len(sys.argv) > 3 else ["r1", "free"]
    if len(sys.argv) > 4:
        STARTS = tuple(float(x) for x in sys.argv[4].split(","))
    name = HERE / "refit.json"
    rows = json.loads(name.read_text())["fits"] if name.exists() else []
    t0 = time.time()
    if not any(r["model"] == "lcdm" for r in rows):
        run([(Q0, 0, None, None), *std_jobs(0, None, None)], w)
        with Pool(w, V.prepare) as p:
            rows += p.map(task, [("lcdm", None, c, None) for c in V.COMBOS], chunksize=1)
        print([(r["data"], r["chi2"]) for r in rows], time.time() - t0, flush=True)
    for d in D0:
        cm = cmax(d); C = np.linspace(0, cm, 12).tolist()
        err = run([(Q0, c, 1.0, d) for c in C] + std_jobs(0.6 * cm, 1.0, d), w)
        print("delta0", d, "cmax", cm, "errors", [e for e in err if e], time.time() - t0, flush=True)
        with Pool(w, V.prepare) as p:
            for o in p.imap(task, [(k, d, c, C) for k in kinds for c in V.COMBOS]):
                rows = [r for r in rows if (r["model"], r["delta0"], r["data"]) != (o["model"], o["delta0"], o["data"])] + [o]
                print(o["model"], d, o["data"], round(o["chi2"], 2), o["history"], "c", round(o["c_de"], 3), "r", round(o["r"], 3), "h", round(o["h"], 4),
                      o.get("local_minima"), o["all"], round(time.time() - t0), flush=True)
                name.write_text(json.dumps({"fits": rows}, indent=1))
