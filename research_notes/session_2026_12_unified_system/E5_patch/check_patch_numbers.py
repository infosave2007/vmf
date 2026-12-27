"""Direct checks behind the texts of the patch. CUSCUTON_VERIF points to the verification folder of a patched copy.

1. M_* ceiling, 2. rho+p of the cuscuton, 3. response today (finite difference against the linear system),
4. chi quanta on a finer and wider grid than in the V7 script, with and without the kink, 5. phi quanta against the start depth.
"""
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["CUSCUTON_VERIF"])
import numpy as np  # noqa: E402
from scipy.integrate import trapezoid  # noqa: E402
import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402
from cuscuton_common import M_PL_GEV, M_STAR_MAX_GEV  # noqa: E402

ref = v6.reference_cycle()
model = v7.Background(ref)
trace, end = model.full()
out = {"M_star": {"sqrt(1e-7) M_Pl": math.sqrt(1e-7) * M_PL_GEV, "constant": M_STAR_MAX_GEV}}


def ratio(b):
    """(rho+p) of the cuscuton over that of field and fluids, from 2 Hdot = -(sum of rho+p)."""
    return (-2 * b["Hdot"] - b["P"]) / b["P"]


cycle = [ratio(model.background(y, br, sg)) for br, sg, y in trace]
fit = v8.strong_cases(v8.load_fits())["planck_desi"]
with v8.variant(fit) as case:
    today = ratio(case["model"].background(case["today"], "density"))
out["cuscuton_rho_plus_p_over_the_rest"] = {"V4_cycle_min": min(cycle), "V4_cycle_max": max(cycle), "today_planck_desi_fit": today}

x = v7.physical_scales(ref)["rho_today"]
mode = v7.ModulatedCycle(0.003 * ref["k0"], ref["x_s"], 1e-8)
smp = {"radiation": 30.0, "today": ref["N_today"]}
mode.cycle(mode.start(ref["phi"]), stop_N=ref["N_today"] + 0.01, samples=smp)
out["response_today"] = {
    "linear_system": float(smp["today"]["zeta"][1]), "linear_system_radiation_era": float(smp["radiation"]["zeta"][1]),
    "finite_difference_as_in_V7": {str(h): v7.efold_response(ref, 0.75, x, h)[0] for h in (0.1, 0.03, 0.01)},
    "finite_difference_at_rho_of_x_today": {str(h): v7.efold_response(ref, 0.75, 1.002 * x, h)[0] for h in (0.1, 0.01)},
    "note": "V7 passes x_today=3H^2 as the total density; rho is larger by 2 delta0 x_s = 0.2 percent."}

delta = json.loads((Path(os.environ["CUSCUTON_VERIF"]) / "research_lqc_cuscuton_v7_origin_structure.json").read_text())["section2_spectrum"]["kinetic_exponent_shift_delta"]
per = v7.DNEFF_PER_RATIO / v7.radiation_charge(ref, 0.0)


def total(e, n, lo=-99.0):
    q, s = per * v7.quanta_energy(e, n), e >= lo
    return float(trapezoid(q[s], e[s] * math.log(10))), q


out["chi_quanta"] = {}
for edge, e in ((v7.EDGE, np.concatenate([np.arange(-28, -5) / 4, np.arange(-20, 17) / 16])), (0.0, np.arange(-16, 13) / 8)):
    n = [v7.wave_number(10.0**p, model, trace, end, lambda phi, w=edge: v7.kinetic_factor(phi, delta, w)[:2]) for p in e]
    t, q = total(e, n)
    out["chi_quanta"][f"edge_{edge:g}"] = {"log10_k_range": [float(e[0]), float(e[-1])], "delta_N_eff": t, "above_k_0.01": total(e, n, -2.0)[0],
                                          "edges_over_peak": [float(q[0] / q.max()), float(q[-1] / q.max())]}
out["phi_quanta_by_start_depth"] = {}
e = np.arange(-24, 15) / 16
for d in (100.0, 250.0, 500.0, 1000.0):
    out["phi_quanta_by_start_depth"][f"{d:g}"] = total(e, [v8.phi_number(10.0**p, model, trace, end, "pair", d) for p in e])[0]
print(json.dumps(out, indent=1))
Path(__file__).with_name("check_patch_numbers.json").write_text(json.dumps(out, indent=1) + "\n")
