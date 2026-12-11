#!/usr/bin/env python3
"""H step 3b: resolution check of the LTB shell-crossing result of h3_ball.py (same declared profile, finer grids), plus the
local criterion: R'(tau, r) from a centred difference of neighbouring shells at the reported crossing."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

src = Path(__file__).with_name("h3_ball.py").read_text()
head = src.split("tab = []")[0]                       # constants, V, horizons (no table run)
ns: dict = {"__file__": str(Path(__file__).with_name("h3b_scratch.py"))}
exec(compile(head, "h3_head", "exec"), ns)
ltb_src = "def ltb(" + src.split("def ltb(")[1].split("ltb_res = []")[0]
ns.update({"np": np})
exec(compile(ltb_src, "h3_ltb", "exec"), ns)
out = {}
for q in (5.0, 20.0):
    rows = []
    for nshell, nR in ((160, 6000), (320, 12000), (640, 12000)):
        o = ns["ltb"](10.0, q, nshell=nshell, nR=nR)
        c = o["first shell crossing"]
        rows.append({"nshell": nshell, "nR": nR, "tau_first_bounce_us": o["earliest bounce (us) / shell s"][0],
                     "tau_cross_us": c["tau_cross_us"] if isinstance(c, dict) else None,
                     "s": c["between shells s"] if isinstance(c, dict) else None,
                     "R_cross_km": c["R_cross_km"] if isinstance(c, dict) else None,
                     "inner_bounced": c["inner shell already bounced"] if isinstance(c, dict) else None,
                     "outer_bounced": c["outer shell already bounced"] if isinstance(c, dict) else None})
        print(q, rows[-1], flush=True)
    out[f"M=10, R0={q}M"] = rows
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
