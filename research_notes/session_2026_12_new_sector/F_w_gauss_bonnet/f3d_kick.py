#!/usr/bin/env python3
"""F_w_gauss_bonnet step 3d (C2): the interior outcome is decided by the sign of the deviation from tracking, not by M.
Re-uses the equations of f3_static (executed up to the interior section) and starts with the O(z)-improved tracking value
q = 1 - (s u^2/2)(1 + 212 z/3), z = s^2 u^3 (f3c_series), plus a relative kick of either sign."""
import json
from pathlib import Path

src = Path(__file__).with_name("f3_static.py").read_text().split("interior = {}")[0]
src = src.replace("OUT.write_text", "pass  # OUT.write_text")
exec(src)  # noqa: S102  (own file, same directory)

out = {}
for label, Msun_ in (("10 Msun", 10.0), ("1e6 Msun", 1e6)):
    Mg = M_geo(Msun_ * MSUN)
    for sv in (1.0, 2.0):
        rows = []
        for u0 in (0.03, 0.06):
            z0 = sv ** 2 * u0 ** 3
            # kick relative to q; the O(z) tracking correction of (1 - q) is -(s u^2/2)(212/3) z (deep-interior value)
            base = -(sv * u0 ** 2 / 2) * (212 / 3) * z0
            for kick in (base, base - 1e-4, base + 1e-4, base - 1e-3, base + 1e-3):
                r_ = integrate_inward(Mg, sv, u0, kick=kick)
                rows.append({k: r_.get(k) for k in ("u_start", "kick", "stop", "u_stop", "r_stop_km", "q_stop", "B_stop_over_Schwarzschild", "junction")})
                rows[-1]["kick_minus_tracking_correction"] = kick - base
        out[f"{label}, s={sv}"] = rows
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    for r_ in v:
        print(k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in r_.items() if a != "junction"}, (r_.get("junction") or {}).get("M_residual_over_M"))
