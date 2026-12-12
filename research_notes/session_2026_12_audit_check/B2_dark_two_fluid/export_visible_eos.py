#!/usr/bin/env python3
"""Export the repo's visible EOS (the one f51 builds) to a plain table.
Only the EOS table is taken from the repo; the TOV/tidal solver in my_two_fluid.py is independent."""
import sys, json, math, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
VER = Path(__file__).resolve().parents[3] / "verification"
sys.path.insert(0, str(VER))
import nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit as f51
t0 = time.time()
eos = f51._build_frozen_f43_visible_eos()
P = np.concatenate([np.geomspace(1.0e-9, eos.P_m, 400, endpoint=False), np.geomspace(eos.P_m, eos.p_max, 1200)])
rows = []
for p in P:
    e, dedp = eos.eps_dedp(float(p))
    rows.append((float(p), float(e), float(dedp), float(eos.n_of_P(float(p)))))
a = np.array(rows)
np.savetxt(Path(__file__).with_name("visible_eos_table.txt"), a, header="P[MeV/fm3] eps[MeV/fm3] deps/dP n_b[fm^-3]; P_m=%r p_max=%r" % (eos.P_m, eos.p_max))
print("P_m", eos.P_m, "p_max", eos.p_max, "rows", len(a), "time", time.time() - t0)
print("mu_B at surface", (a[0,1]+a[0,0])/a[0,3], "mu_B at P_m", [(r[1]+r[0])/r[3] for r in a if abs(r[0]-eos.P_m)<1e-12])
