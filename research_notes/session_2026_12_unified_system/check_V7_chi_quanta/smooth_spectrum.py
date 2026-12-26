"""Power and tilt of the V7 light field when F reaches 1 smoothly |width| before phi=40. Usage: as chi_quanta.py."""
import json
import math
from pathlib import Path

import chi_quanta as c

v7, orig = c.v7, c.v7.kinetic_factor
ref = json.load(open(Path(v7.__file__).with_suffix(".json")))
sec = next(s for k, s in ref.items() if k.startswith("section2"))
scales = v7.physical_scales(c.REF)
pivot = v7.K_PIVOT / scales["k0_inv_Mpc"] * c.REF["k0"]
out = {"recorded_power": sec["chi_power_at_pivot"]}
for w in (0.0, -1.0, -2.0, -3.0, -5.0, -7.0):
    v7.kinetic_factor = lambda phi, d, w=w: (*c.smooth_factor(phi, w), 0.0)  # chi_power uses b and b' only
    c_orig = orig

    def base(phi, d):
        return c_orig(phi, d)
    # smooth_factor itself needs the original V7 function.
    c.v7 = type("V7", (), {"PERIOD": v7.PERIOD, "WELL": v7.WELL, "kinetic_factor": staticmethod(base)})
    p = [v7.chi_power(pivot * math.exp(q), c.DELTA, c.TRACE, c.END, c.MODEL)[1] for q in (-1.0, 0.0, 1.0)]
    out[str(w)] = {"b_at_phi_39p5_and_38": [v7.kinetic_factor(x, c.DELTA)[0] for x in (39.5, 38.0)], "power": p[1], "n_s": 1 + math.log(p[2] / p[0]) / 2}
print(json.dumps(out, indent=1))
Path(__file__).with_name("smooth_spectrum.json").write_text(json.dumps(out, indent=1))
