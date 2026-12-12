#!/usr/bin/env python3
"""Own audit of the NVG-Bridge8 scalar potential U_ch(Phi), Phi = g_s s (no repo imports)."""
import json, os, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
fp = json.load(open(os.path.join(HERE, "c11_w_field.json")))["winner_params_recomputed"]
c2, b3, b4, b6, MN, gs = fp["c2_MeV2"], fp["b3"], fp["b4"], fp["b6_MeV_minus2"], 939.0, fp["g_s_ch"]
def audit(b6v, c2=c2, b3=b3, b4=b4):
    U = lambda P: 0.5 * c2 * P**2 + b3 * MN * P**3 / 3 + 0.25 * b4 * P**4 + b6v * P**6 / 6
    # stationary: c2 + b3 MN P + b4 P^2 + b6 P^4 = 0
    r = np.roots([b6v, 0, b4, b3 * MN, c2]) if b6v != 0 else np.roots([b4, b3 * MN, c2])
    st = []
    for x in r:
        if abs(x.imag) < 1e-7 * max(1, abs(x.real)):
            P = x.real; upp = c2 + 2 * b3 * MN * P + 3 * b4 * P * P + 5 * b6v * P**4
            st.append({"Phi_MeV": P, "s_MeV": P / gs, "U_MeV4": U(P), "type": "min" if upp > 0 else "max", "Mstar_MeV": MN - P})
    # zeros of U/Phi^2
    z = np.roots([b6v / 6, 0, b4 / 4, b3 * MN / 3, c2 / 2]) if b6v != 0 else np.roots([b4 / 4, b3 * MN / 3, c2 / 2])
    zeros = [x.real for x in z if abs(x.imag) < 1e-7 * max(1, abs(x.real))]
    g = np.linspace(-6000, 6000, 240001); g = g[g != 0]
    return {"b6": b6v, "stationary_points_other_than_0": st, "U_zero_crossings_Phi_MeV": zeros,
            "min_U_over_Phi2_on_grid": float(np.min(U(g) / g**2)), "argmin_Phi_MeV": float(g[np.argmin(U(g) / g**2)]),
            "bounded_and_positive": bool(b6v > 0 and len(zeros) == 0)}
OUT = {"winner": audit(b6), "b6_zero_same_other_couplings": audit(0.0),
       "note": "b6=0 row keeps c2,b3,b4 fixed (not recalibrated); it shows where the quartic alone turns over"}
OUT["terms_at_saturation_Phi_356MeV"] = {"quadratic": 0.5 * c2 * 356.196**2, "cubic": b3 * MN * 356.196**3 / 3, "quartic": 0.25 * b4 * 356.196**4, "sextic": b6 * 356.196**6 / 6}
OUT["terms_at_10n0_Phi_837MeV"] = {"quadratic": 0.5 * c2 * 837.3**2, "cubic": b3 * MN * 837.3**3 / 3, "quartic": 0.25 * b4 * 837.3**4, "sextic": b6 * 837.3**6 / 6}
json.dump(OUT, open(os.path.join(HERE, "c13b_nvg_potential.json"), "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
