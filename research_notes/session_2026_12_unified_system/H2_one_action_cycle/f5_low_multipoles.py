#!/usr/bin/env python3
"""F5: CMB multipoles l=2..10 for a source that shifts the frozen phi by r times the V7 shift per unit zeta.

Transfer = adiabatic + r (V7 modulated - adiabatic). V7/V8 machinery, late parameters of the data fits, any delta0 and P.
r is taken from the delta N calculation: r=(dphi_freeze/dzeta)/(-2 sqrt 6).
"""
import json
import math
import sys
from contextlib import contextmanager

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import trapezoid
from scipy.special import spherical_jn

from common import CACHE, HERE, OMEGA_R_H2, SETS, Model, Params, late_universe, save
import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
from h2core import PHI_FREEZE_40, x0_of


@contextmanager
def v8_case(name, P=40.0):
    """V8 variant() with delta0 and P free. For P!=40 c_r is lowered until phi freezes at the scaled point."""
    d = SETS[name]
    keep = v6.POTENTIAL, v6.DELTA0, v6.C_GAM_R, v4.F_MAT_BENCH, v7.PERIOD
    try:
        late = late_universe(d["omega_m"], d["h"], d["c_de"], d["xs"], d["delta0"], P)
        x0 = x0_of(d["h"], 2.2e16)
        M = Model(Params(P=P, c_de=d["c_de"], V_DE=late["V_DE_over_x0"] * x0, x_s=d["xs"] * x0, delta0=d["delta0"]))
        v6.POTENTIAL, v6.DELTA0, v7.PERIOD = M.V, d["delta0"], P
        ref = {"x_s": M.p.x_s, "phi": 1.309018009, "k0": 1.0}
        target = PHI_FREEZE_40 * P / 40
        if P != 40.0:
            v6.C_GAM_R = 3e-8 * math.exp(-(target - PHI_FREEZE_40) / 1.2247448)
        for _ in range(6):
            model = v7.Background(ref)
            y, _ = model.leave_bounce()
            y, pts = model.run(y, "density", lambda _s, b: math.log(3 * b["H"]**2 / x0), -1)
            b = model.background(y, "density")
            err = (b["rm"] / x0) / (b["rr"] / x0)**0.75 / (d["omega_m"] / late["omega_r"]**0.75)
            v4.F_MAT_BENCH /= err
            frz = next(p[0] for p in pts if p[5] > 40)
            if P != 40.0:
                v6.C_GAM_R *= math.exp((frz - target) / 1.2247448)
        assert abs(err - 1) < 1e-5 and abs(frz - target) < 1e-4, (err, frz, target)
        ref.update(N_today=float(y[5]), k0=math.sqrt(x0 / 3) * math.exp(y[5]))
        yield ref, d
    finally:
        v6.POTENTIAL, v6.DELTA0, v6.C_GAM_R, v4.F_MAT_BENCH, v7.PERIOD = keep


def quadratic(ref, h, n_ratio=60):
    """C_l pieces: D_l(r)=aa+2 r ab+r^2 bb, b=modulated-adiabatic. Same steps as v7.low_multipoles."""
    grid = ref["N_today"] - math.log(1091) * np.linspace(1, 0, 121)
    ratios = np.geomspace(0.003, 60.0, n_ratio)
    sw, dip, pot, late = [], [], [], []
    for m in ratios:
        model = v7.ModulatedCycle(m * ref["k0"], ref["x_s"], 1e-8)
        samples = {"radiation": 30.0, **{str(i): N for i, N in enumerate(grid)}}
        model.cycle(model.start(ref["phi"]), stop_N=ref["N_today"] + 0.01, samples=samples)
        rows = [samples[str(i)] for i in range(len(grid))]
        z = samples["radiation"]["zeta"]
        assert max(max(r["ham"], r["mom"]) for r in rows) < 1e-6 and abs(z[1] - 0.25) < 1e-6
        late.append(rows[-1]["zeta"] / z)
        sw.append((rows[0]["monopole"] + rows[0]["Phi"]) / z)
        dip.append(rows[0]["dipole"] / z)
        pot.append([r["Phi"] / z for r in rows])
        hub = np.array([r["H"] for r in rows])
    speed = CubicSpline(grid, ref["k0"] / (np.exp(grid) * hub))
    lk = np.linspace(math.log(ratios[0]), math.log(ratios[-1]), 4000)
    k = np.exp(lk)
    on = lambda t: CubicSpline(np.log(ratios), np.array(t))(lk)  # noqa: E731
    fine = np.linspace(grid[0], grid[-1], 481)
    dist = np.array([speed.integrate(N, grid[-1]) for N in fine])
    slope = CubicSpline(grid, on(pot), axis=1)(fine, 1)
    sw, dip = on(sw), on(dip)
    prim = v7.A_S * (k * h / 2997.92458 / v7.K_PIVOT)**(v7.N_S - 1)
    out = []
    for ell in range(2, 11):
        x = k * dist[0]
        th = sw * spherical_jn(ell, x)[:, None] + dip * spherical_jn(ell, x, True)[:, None]
        th = th + 2 * trapezoid(slope * spherical_jn(ell, np.outer(k, dist))[:, :, None], fine, axis=1)
        a, b = th[:, 0], th[:, 1] - th[:, 0]
        n = 4 * math.pi * ell * (ell + 1) / (2 * math.pi) * 2.7255e6**2
        out.append([n * float(trapezoid(prim * q, lk)) for q in (a * a, a * b, b * b)])
    return out, [float(q) for q in late[0]]


def penalty(pieces, r, f_sky=0.86):
    """Delta chi^2 (modulated - adiabatic) at l=2..10 with the V7 Gaussian likelihood, and D_l."""
    s, D = 0.0, []
    for ell, (obs, (aa, ab, bb)) in enumerate(zip(v7.PLANCK_LOW_TT, pieces), 2):
        m = aa + 2 * r * ab + r * r * bb
        D.append(m)
        s += f_sky * (2 * ell + 1) * (obs * (1 / m - 1 / aa) + math.log(m / aa))
    return s, D


def main():
    f4 = json.loads((HERE / "f4_deltaN.json").read_text())
    unit = -2 * math.sqrt(6)
    scan = {r["chi0"]: r for r in f4["A_scan_chi0"]}
    B = {(r["f"], r["theta0"]): r for r in f4["B_scan"] if "failed" not in r}
    C = {(r["m"], r["alpha"]): r for r in f4["C_scan"]}
    shifts = {"V7": 1.0, "A chi0=0.5 (declared)": f4["A:pd_dovekie_d1"]["dphi_freeze_dzeta"] / unit,
              "A chi0=0.1": scan[0.1]["dphi_freeze_dzeta"] / unit, "A chi0=1": scan[1.0]["dphi_freeze_dzeta"] / unit,
              "B f=0.2 theta0=2.5": B[(0.2, 2.5)]["dphi_freeze_dzeta"] / unit, "B f=0.2 theta0=3.0": B[(0.2, 3.0)]["dphi_freeze_dzeta"] / unit,
              "B f=0.3 theta0=3.1": B[(0.3, 3.1)]["dphi_freeze_dzeta"] / unit,
              "C m=1e-14": C[(1e-14, 1e-6)]["dphi_freeze_dzeta"] / unit, "C m=1e-17": C[(1e-17, 1e-6)]["dphi_freeze_dzeta"] / unit}
    out = {"shifts_r": shifts, "cases": {}}
    cases = [(n, 40.0) for n in SETS] + [(n, 50.81797083) for n in ("pd_dovekie_d1", "pd_d1", "pd_dovekie_d03")]
    for name, P in cases:
        cache = CACHE / f"f5_{name}_{P:.3f}.json"
        if cache.exists():
            pieces, late = json.loads(cache.read_text())
        else:
            with v8_case(name, P) as (ref, d):
                pieces, late = quadratic(ref, d["h"])
            cache.write_text(json.dumps([pieces, late]))
        row = {"P": P, "x_s_over_x0": SETS[name]["xs"], "delta0": SETS[name]["delta0"], "pieces_aa_ab_bb": pieces, "zeta_today_over_radiation_V7": late[1],
               "D2_D3_adiabatic": [pieces[0][0], pieces[1][0]], "sources": {}}
        for lab, r in shifts.items():
            s, D = penalty(pieces, r)
            row["sources"][lab] = {"R_today": 1 + r * (late[1] - 1), "delta_chi2": s, "D2": D[0], "D3": D[1]}
        g = np.linspace(0, 1, 401)
        pen = np.array([penalty(pieces, r)[0] for r in g])
        row["largest_r_with_penalty_below_2"] = float(g[pen < 2][-1])
        if P == 40.0 and f"A:{name}" in f4:
            row["R_today_deltaN_minus_linear"] = f4[f"A:{name}"]["R_today"] - row["sources"]["A chi0=0.5 (declared)"]["R_today"]
        out["cases"][f"{name}:P={P:.2f}"] = row
        print(name, P, {k: round(v["delta_chi2"], 2) for k, v in row["sources"].items()}, row["largest_r_with_penalty_below_2"],
              row.get("R_today_deltaN_minus_linear"), flush=True)
        save("f5_low_multipoles.json", out)


if __name__ == "__main__":
    main()
