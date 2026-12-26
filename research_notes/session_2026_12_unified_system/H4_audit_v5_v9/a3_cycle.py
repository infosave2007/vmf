"""A3. zeta through a complete V4 cycle in the own system; two fluids and one fluid."""
import json, time
from pert import *
out = {}
m, phi, hist = settled(X_S)
out["background"] = {"phi_bounce": phi, "dN": hist[-1][1], "author": [1.309018052618356, 72.6770075713338]}
rec = {1e-3: (1, 1), 1.0: (0.9899, 0.8106), 10.0: (0.8777, 0.04435), 100.0: (0.4321, 0.001098)}
def one(m, phi, r, label, starts=((0.0, 1.0),)):
    t = time.time(); k = r * K0
    segs, _ = run(m, phi, k, starts)
    tr = trace(m, segs, k)
    today = at_N(m, segs, N0, k)
    row = {"case": label, "k_over_k0": r, "zeta_today": today["zeta"], "zeta_next_bounce": tr[-1][2]["zeta"],
           "zeta_turnaround": min(tr, key=lambda q: abs(q[2]["H"]) if q[0] == "turn" else 9)[2]["zeta"],
           "max_abs_zeta": max(abs(q[2]["zeta"]) for q in tr), "max_constraint_error": max(q[2]["ham"] for q in tr),
           "Phi_over_zeta_N30": at_N(m, segs, 30.0, k)["Phi"] / at_N(m, segs, 30.0, k)["zeta"],
           "by_stage": {f"{i}_{s}": next(q[2]["zeta"] for q in reversed(tr) if q[1] == i) for i, s in enumerate(["bounce", "kination", "hot era and dark energy", "turnaround", "contraction", "bounce2"])},
           "entropy_N30": at_N(m, segs, 30.0, k)["entropy"], "seconds": round(time.time() - t, 1)}
    if r in rec: row["V6_today_next_bounce"] = rec[r]
    print(json.dumps(row), flush=True); return row
rows = [one(m, phi, r, "scalar+radiation+matter") for r in (1e-3, 1.0, 10.0, 100.0)]
rows.append(one(m, phi, 1e-3, "second mode u=1,z=0", ((1.0, 0.0),)))
m1, phi1, h1 = settled(X_S, f_mat=1e-60)
out["one_fluid_background"] = {"phi_bounce": phi1, "dN": h1[-1][1], "phase_spread": abs(h1[-1][0] - h1[-2][0])}
rows += [one(m1, phi1, r, "scalar+radiation only") for r in (1e-3, 1.0)]
out["rows"] = rows
json.dump(out, open("a3_cycle.json", "w"), indent=1)
print(out["background"], out["one_fluid_background"])
