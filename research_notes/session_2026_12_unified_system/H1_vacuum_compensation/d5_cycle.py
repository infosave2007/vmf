#!/usr/bin/env python3
"""D5: complete V4/V8 cycle at the r=1 best fits, for any delta0.

v8.variant is wired to delta0=1 through v6.DELTA0 and through the default of late_universe.
Here both are replaced; module globals are restored on exit. No repository file is changed.
Also: sensitivity of V_freeze to the reheating coupling c_r (the input of the relation r=1).
"""
import json, math, sys
from pathlib import Path

import numpy as np

import h1lib as H
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
from h1lib import v4, v8

HERE = Path(__file__).resolve().parent


def cycle(om, h, c, r, d, n_cycles=2):
    L = H.late(om, h, c, r, d)
    x0 = v8.today_x(h)
    saved = v6.POTENTIAL, v4.F_MAT_BENCH, v6.DELTA0
    try:
        v6.DELTA0 = d
        v6.POTENTIAL = v4.make_periodic_hbb_potential(V_DE=L["A"] * x0, c_de=c)
        ref = {"x_s": L["s"] * x0, "phi": v6.reference_cycle()["phi"], "k0": 1.0}
        model = v7.Background(ref)
        for _ in range(4):
            start, _ = model.leave_bounce()
            y, pts = model.run(start, "density", lambda _s, b: math.log(3 * b["H"]**2 / x0), -1)
            b = model.background(y, "density")
            err = (b["rm"] / x0) / (b["rr"] / x0)**0.75 / (om / L["omega_r"]**0.75)
            v4.F_MAT_BENCH /= err
        trace, end = model.full()
        phase = end[0] % v7.PERIOD
        # displaced start: the return map contracts, so this tests an attractor and not one lucky orbit
        shifted = dict(ref, phi=ref["phi"] + 1e-3)
        _, end2 = v7.Background(shifted).full()
        frozen = next(p[0] for p in pts if p[5] > 30)
        ph0, N0 = y[0], y[5]
        fut = np.array([[p[0], p[1], model.background(p, br, sg)["H"]] for br, sg, p in trace if sg > 0 and br != "bounce" and p[5] >= N0])
        xmin = min(3 * model.background(p, br, sg)["H"]**2 for br, sg, p in trace if sg > 0 and br == "density")
        t = float(np.sum(2 * np.diff(fut[:, 0]) / (fut[1:, 1] + fut[:-1, 1])))
        return {"delta0": d, "r": r, "omega_m": om, "h": h, "c_de": c, "x_s_over_x0": L["s"], "V_freeze_over_x0": L["Vf"],
                "V_DE_over_rho_c": L["A"] * x0, "phase_return_error": float(abs(phase - ref["phi"])),
                "phase_error_after_1e-3_shift": float(abs(end2[0] % v7.PERIOD - ref["phi"])),
                "frozen_phi": float(frozen), "frozen_phi_minus_assumed": float(frozen - v8.PHI_FREEZE), "matter_match_error": float(abs(err - 1)),
                "phi_today_cycle_minus_late": float(ph0 - L["phi"][-1]), "N_today": float(N0), "dN_total": float(end[5]),
                "omega_m_cycle": float(b["rm"] / x0), "Gyr_today_to_turnaround": t * math.sqrt(x0 / 3) * v8.HUBBLE_GYR / (100 * h)}
    finally:
        v6.POTENTIAL, v4.F_MAT_BENCH, v6.DELTA0 = saved


def freeze_sensitivity():
    """phi_freeze against ln c_r at the V4 benchmark; V_freeze ~ exp(A g)."""
    ref = v6.reference_cycle()
    rows = []
    for lr in (-2.0, -1.0, 0.0, 1.0, 2.0):
        m = v7.Background(ref, lr, 0.75 * lr)
        y, _ = m.leave_bounce()
        y, _ = m.run(y, "density", lambda s, _b: s[5] - 35.0, 1)
        rows.append({"c_r": 3e-8 * math.exp(lr), "phi_freeze": float(y[0])})
    slope = (rows[3]["phi_freeze"] - rows[1]["phi_freeze"]) / 2
    out = {"rows": rows, "dphi_dlncr": slope, "dlnV_dlncr": {}}
    for c in (1.0, 1.4, 1.8, 2.2):
        s = v4.make_periodic_hbb_potential(V_DE=1.0, c_de=c)
        V, Vp = s(v8.PHI_FREEZE)
        out["dlnV_dlncr"][str(c)] = Vp / V * slope
    c = 1.4
    s = v4.make_periodic_hbb_potential(V_DE=1.0, c_de=c)
    vals = np.array([s(p)[0] for p in np.linspace(3, 37, 1701)])
    out["plateau_V_range_over_Vfreeze_c1.4"] = [float(vals.min() / s(v8.PHI_FREEZE)[0]), float(vals.max() / s(v8.PHI_FREEZE)[0])]
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        for d in (0.3, 1.0):
            print(json.dumps(cycle(0.315, 0.67, 1.3, 1.0, d), indent=1))
        print(json.dumps(freeze_sensitivity(), indent=1))
        sys.exit()
    fits = json.loads((HERE / "fits.json").read_text())["fits"]
    rows = []
    for f in fits:
        if f["model"] == "r1":
            rows.append({"data": f["data"], **cycle(f["Omega_m"], f["h"], f["c_de"], 1.0, f["delta0"])})
            print(rows[-1]["data"], rows[-1]["delta0"], rows[-1]["phase_return_error"], rows[-1]["phase_error_after_1e-3_shift"], flush=True)
    (HERE / "d5_cycle.json").write_text(json.dumps({"cycles": rows, "freeze_sensitivity": freeze_sensitivity(),
        "max_phase_return_error": max(r["phase_return_error"] for r in rows)}, indent=1))
