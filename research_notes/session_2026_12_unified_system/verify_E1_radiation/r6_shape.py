"""Shape of the well: own charge of phi, own gravitons, own chi; s from solved edges, not from three powers. Also what threshold of g or of Delta N_eff gives s=1.
For the wells whose cycle did not close in the block (alpha 2200, 4400): own early and late integration tells where phi stops."""
import json, math
import numpy as np
from scipy.optimize import brentq
import r1_quanta as r1
from r2_region import Model, Fast, region, HERE
from r3_cycle import late
E = np.arange(-24, 15) / 12
out = {"rows": []}
B = json.load(open(HERE / "r2_region.json"))
A = json.load(open(HERE / "r1_quanta.json"))
M = Model(C=B["charges"]); M.spec = tuple(np.array(B["chi_table"][k]) for k in ("log10_k", "delta", "ln_P_over_hbar"))
F = Fast(M)
out["s_against_g_limit"] = {str(g): region(F, 0.076, g)["s"] for g in (0.8, 1.0, 1.2, 1.5)}
out["g_limit_for_s_1"] = brentq(lambda g: region(F, 0.076, g)["s"] - 1, 1.0, 2.0, xtol=1e-3)
out["cap_for_s_1"] = brentq(lambda c: region(F, c)["s"] - 1, 0.1, 0.2, xtol=1e-4)
print(out, flush=True)
for alpha, Ve in ((400.0, 0.25), (1500.0, 0.25), (1100.0, 0.03), (1100.0, 0.1), (1100.0, 0.5), (1100.0, 0.75), (2200.0, 0.25)):
    w = r1.Well(alpha, Ve)
    c = {"phi": r1.charge(w, "pair", E, depth=60.0)[0], "chi": r1.charge(w, "chi", E[::2], depth=300.0)[0] if alpha == 1100.0 else 0.04, "grav": r1.charge(w, "grav", E[::2], depth=300.0)[0]}
    r = {"alpha": alpha, "V_ek": Ve, "phase": w.phase, "charges": c}
    M = Model(alpha, Ve, C=c)
    try:
        r["cycle_2.2e16_3e-8"] = {k: float(v) for k, v in late(M, M.point(2.2e16, 3e-8)).items() if k in ("phi_frozen", "N_DE", "phase_error", "peak", "dNeff")}
    except Exception as e:
        r["cycle_failed"] = f"{type(e).__name__}: {e}"
        r["phi_frozen"] = M.point(2.2e16, 3e-8)["phi_frozen"]
    try:
        # chi of V7 follows |V_trough| of alpha=1100 only if the exponent of F is that of the well
        if alpha == 1100.0:
            M.table(-28.0, -25.5, 5)
            g = region(Fast(M))
            r.update({k: g[k] for k in ("s", "E_b", "c_r")})
    except Exception as e: r["region_failed"] = f"{type(e).__name__}: {e}"
    out["rows"].append(r)
    print(r, flush=True)
    (HERE / "r6_shape.json").write_text(json.dumps(out, indent=1, default=float))
