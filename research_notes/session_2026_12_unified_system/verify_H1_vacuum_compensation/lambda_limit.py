#!/usr/bin/env python3
"""Does the frozen law go continuously to LCDM? Same parameters, delta0 -> 0, CLASS table branch against the Lambda branch."""
import json, numpy as np
import refit as R, vlib as V
V.prepare(); sz = V.sizes(); F = json.loads((R.HERE / "refit.json").read_text())["fits"]
e = np.concatenate([[0], np.cumsum(sz)])
L = next(f for f in F if f["model"] == "lcdm" and f["data"] == "planck_desi"); q = np.array(L["q"]); h = L["h"]; om = V.omega_m(q, h)
parts = lambda v: {b: round(float(v[e[i]:e[i + 1]] @ v[e[i]:e[i + 1]]), 3) for i, b in enumerate(V.BLOCKS)}  # noqa: E731
v0, d0 = V.class_vector(q, h, None, "l"); out = [{"case": "Lambda", "h": h, "tot": float(v0[:e[5]] @ v0[:e[5]]), "sigma8": d0[2], **parts(v0)}]
for d in (1e-6, 1e-4, 1e-3, 4e-3):
    B = V.Late(om, h, 0.0, d, r=1.0, n=2001)
    v, der = V.class_vector(q, h, B, "l"); out.append({"case": f"delta0={d}", "tot": float(v[:e[5]] @ v[:e[5]]), "sigma8": der[2], **parts(v)})
for o in out: print(o, flush=True)
(R.HERE / "lambda_limit.json").write_text(json.dumps(out, indent=1))
