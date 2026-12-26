#!/usr/bin/env python3
"""F6 (part 1): vacuum production at the bounce for one massless minimal degree of freedom, V8 method, no phidot^4 source.

q1/hbar = int k^4 |beta|^2/(2 pi^2) dlnk with k=k/a at the bounce; rho a^4 = hbar_eff q1 in units rho_c.
Gravitons: 2 q1. A massless minimally coupled scalar obeys the same mode equation.
"""
import json
import math
from pathlib import Path

import numpy as np

import h2core as h2  # noqa: F401  (sets the path)
import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
import research_lqc_cuscuton_v8_data_comparison as v8

ref = v6.reference_cycle()
model = v7.Background(ref)
trace, end = model.full()
e = np.arange(-32, 12, 2) / 16


def run():
    n = np.array([v8.graviton_number(10.0**q, model, trace, end) for q in e])
    return n, float(np.trapezoid(10**(4 * e) * n / (2 * math.pi**2), e * math.log(10)))


n0, q_v8 = run()
v6.C_GAM_R = 0.0
n1, q1 = run()
out = {"log10_k": e.tolist(), "number_no_source": n1.tolist(), "q1_over_hbar": q1, "q1_over_hbar_with_V4_source": q_v8,
       "V8_total_GW_charge_at_2.2e16": 2 * v7.HBAR * q_v8, "charge_V4": v8.radiation_charge(ref, 0.0) if False else None,
       "DNEFF_PER_RATIO": v8.DNEFF_PER_RATIO, "max_difference_number": float(np.max(np.abs(n1 / n0 - 1)))}
v6.C_GAM_R = 3e-8
ch = v8.radiation_charge(ref, 0.0)
out["charge_V4"] = ch
out["delta_N_eff_V4_reproduced"] = v8.DNEFF_PER_RATIO * 2 * v7.HBAR * q_v8 / ch
print(json.dumps(out, indent=1))
Path(__file__).with_name("f6_gravitons.json").write_text(json.dumps(out, indent=1))
