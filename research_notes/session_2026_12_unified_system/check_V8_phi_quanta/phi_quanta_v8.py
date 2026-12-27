"""Quanta of phi from the bounce of the published V4-V8 cycle, and their share of the radiation (V8 counts gravitons only).

Usage: python3 phi_quanta_v8.py /path/to/cuscuton-cycles/verification
Gauge-invariant pair (u, z) of cuscuton_common.py (canonical norm turns a short wave into a rotation), and the plain test field
with V''. phidot^4 source left out: at the bounce it is c_r*v^2 ~ 1e-10 of the rates.
Control: graviton number of V8 from the same background and the same quadrature.
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402
from cuscuton_common import cuscuton_frame_norm, cuscuton_frame_rates  # noqa: E402
from research_lqc_cuscuton_v8_data_comparison import v6  # noqa: E402

R3 = math.sqrt(3)
REF = v6.reference_cycle()
D0X = REF["x_s"]


def V1(p):
    return v6.POTENTIAL(p)[1]


def V2(p, h=1e-4):
    return (V1(p - 2 * h) - 8 * V1(p - h) + 8 * V1(p + h) - V1(p + 2 * h)) / (12 * h)


def H_of(q):
    return math.sin(q) * math.cos(q) / R3


def bg_rates(y):   # phi, v, q, N;  H = sin q cos q/sqrt3, screening is negligible at these densities (x_s ~ 1e-110)
    return [y[1], -3 * H_of(y[2]) * y[1] - V1(y[0]), R3 / 2 * y[1]**2, H_of(y[2])]


def background(reach):
    y0 = [REF["phi"], math.sqrt(2 * (1 + 2 * D0X - v6.POTENTIAL(REF["phi"])[0])), 0.0, 0.0]
    stop = lambda _t, y: y[3] - reach  # noqa: E731
    stop.terminal = True
    o = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True, events=stop)
    return [solve_ivp(lambda t, y: bg_rates(y), (0, s * 1e12), y0, **o) for s in (-1, 1)]


def number(k, B, mode, depth):
    def edge(sol):
        for t in sol.t:
            y = sol.sol(t)
            if k * math.exp(-y[3]) > 0 and abs(t) > 0.5 and abs(v6.POTENTIAL(y[0])[0]) < 1e-9 and k > depth * math.exp(y[3]) * abs(y[1]):
                return t
        raise RuntimeError("background too short")
    t0, t1 = edge(B[0]), edge(B[1])
    y0 = B[0].sol(t0)
    if mode == "cuscuton":
        def rates(y, Y):
            a = cuscuton_frame_rates(H_of(y[2]), (k * math.exp(-y[3]))**2, y[1], V1(y[0]))
            return [a[0] * Y[0] + a[1] * Y[2], a[0] * Y[1] + a[1] * Y[3], a[2] * Y[0] + a[3] * Y[2], a[2] * Y[1] + a[3] * Y[3]]
        norm = lambda y: np.diag(cuscuton_frame_norm((k * math.exp(-y[3]))**2, y[1], math.exp(3 * y[3])))  # noqa: E731
    else:
        curv = V2 if mode == "test" else (lambda p: 0.0)
        def rates(y, Y):
            a3 = math.exp(3 * y[3])
            w = -a3 * ((k * math.exp(-y[3]))**2 + curv(y[0]))
            return [Y[2] / a3, Y[3] / a3, w * Y[0], w * Y[1]]
        norm = lambda y: np.diag([math.sqrt(k) * math.exp(y[3]), math.exp(-y[3]) / math.sqrt(k)])  # noqa: E731
    M0 = np.linalg.inv(norm(y0))
    r = solve_ivp(lambda t, s: [*bg_rates(s[:4]), *rates(s[:4], s[4:])], (t0, t1), [*y0, *M0.ravel()], method="DOP853", rtol=1e-10, atol=1e-13)
    T = norm(r.y[:4, -1]) @ r.y[4:, -1].reshape(2, 2)
    return (float((T * T).sum()) - 2) / 4, float(np.linalg.det(T))


if __name__ == "__main__":
    from multiprocessing import Pool
    ex = np.arange(-24, 17) / 16
    B = background(8.0)

    def job(a):
        return number(10.0**a[0], B, a[1], a[2])
    out = {"phi_bounce": REF["phi"], "x_s": REF["x_s"], "V_bounce": float(v6.POTENTIAL(REF["phi"])[0]), "log10_k": ex.tolist()}
    charge = v8.radiation_charge(REF, 0.0)
    with Pool(4) as pool:
        for mode, depth in (("cuscuton", 100.0), ("cuscuton", 250.0), ("test", 100.0), ("tensor", 100.0)):
            r = pool.map(job, [(e, mode, depth) for e in ex], 1)
            n = np.array([x[0] for x in r])
            q = np.array([10**(4 * e) for e in ex]) * n / (2 * math.pi**2) * (2 if mode == "tensor" else 1)
            c = float(np.trapezoid(q, ex * math.log(10)))
            out[f"{mode}_{depth:g}"] = {"n": n.tolist(), "charge_hbar": c, "delta_N_eff": c * v7.HBAR / charge * v8.DNEFF_PER_RATIO,
                                       "det_error": max(abs(x[1] - 1) for x in r), "edges_over_peak": [float(q[0] / q.max()), float(q[-1] / q.max())]}
            print(mode, depth, {a: b for a, b in out[f"{mode}_{depth:g}"].items() if a != "n"}, flush=True)
    rows = []
    d = out["cuscuton_100"]["charge_hbar"]
    v4r = json.loads((Path(sys.argv[1]) / "research_lqc_cuscuton_v4_hot_big_bang.json").read_text())["section2_two_sided_treh_eb_window"]["refitted_coupling_scan"]["rows"]
    for r in v4r:
        ch = v8.radiation_charge(REF, math.log(r["c_gam_r"] / v6.C_GAM_R))
        f = v7.HBAR / ch * v8.DNEFF_PER_RATIO
        rows.append({"c_gam_r": r["c_gam_r"], "passes_V4": r["passes"], "gravitons": out["tensor_100"]["charge_hbar"] * f, "phi": d * f})
        print(rows[-1], flush=True)
    out["rows"] = rows
    Path(__file__).with_name("phi_quanta_v8.json").write_text(json.dumps(out, indent=1))
