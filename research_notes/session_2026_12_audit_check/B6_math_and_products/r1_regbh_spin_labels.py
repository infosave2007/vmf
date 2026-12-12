#!/usr/bin/env python3
"""B6 6.7: own recomputation of the two spin columns of the regbh-bench 0.2.0 README table
(horizon-existence threshold vs Kerr spin with the same ISCO efficiency). No package code is executed;
the efficiency column eta_max is read from the README text of the sdist (data)."""
import json, math, re, sys
from pathlib import Path
from scipy.optimize import brentq, minimize_scalar
G_M_SUN_KM, ELL = 1.476625038, 2.201673
def a_horizon_max(M):
    l = ELL / (G_M_SUN_KM * M)
    f = lambda r: -(2 * r**4 / (r**3 + 2 * l * l) - r * r)   # a^2 = 2 m(r) r - r^2 at Delta = 0
    res = minimize_scalar(f, bounds=(0.05, 2.5), method="bounded", options={"xatol": 1e-12})
    return math.sqrt(max(0.0, -res.fun))
def kerr_eta(a):
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3)); z2 = math.sqrt(3 * a * a + z1 * z1)
    r = 3 + z2 - math.sqrt((3 - z1) * (3 + z1 + 2 * z2))
    return 1 - math.sqrt(1 - 2 / (3 * r))
readme = Path(sys.argv[1]).read_text(encoding="utf-8")
rows = []
for m in re.finditer(r"\| `([\d.]+)` \| `([\d.]+)` \| `([\d.]+)` \| `([\d.]+)` \|", readme):
    M, a_kh, eta, a_kerr = map(float, m.groups())
    a_eq = brentq(lambda a: kerr_eta(a) - eta, 0.0, 0.999999)
    rows.append({"M_Msun": M, "readme_a_max_KH": a_kh, "own_horizon_threshold": round(a_horizon_max(M), 4),
                 "readme_eta_max": eta, "readme_a_Kerr_eta_matched": a_kerr, "own_Kerr_spin_with_that_eta": round(a_eq, 3)})
hdr = [l for l in readme.splitlines() if "a_max" in l]
out = {"table_header_lines": hdr, "rows": rows}
Path(__file__).with_name("r1_regbh_spin_labels.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
