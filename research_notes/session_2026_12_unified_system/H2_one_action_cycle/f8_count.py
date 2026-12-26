#!/usr/bin/env python3
"""F8: free functions and numbers before (V4+V7+V8) and after. The lists are explicit so that anybody can dispute an entry."""
from common import save

COMMON = {"functions": ["U(Psi)", "V(phi)"],
          "numbers": ["E_b", "delta0", "x_s", "P", "V_ek", "alpha_well", "c_de", "V_DE", "g2=0.45", "g3=0.18", "g4=0.05"]}
BEFORE = {"functions": ["source rate Gamma=c phidot^2 (friction phidot^4)", "gate S(theta)", "F(phi) with reset", "modulation c_r(1+g chi)", "damping window and mass of chi"],
          "numbers": ["c_r", "f_mat", "H_sw", "power 3/4", "delta", "floor 130", "F reset 24", "F reset 31", "g", "damping rate 30 H0", "mass 30 H0", "window 24", "window 33"]}
AFTER = {"functions": ["F(phi) with reset", "m(phi)", "A(phi)"],
         "numbers": ["alpha=Gamma/m", "B", "m", "chi_0", "delta", "floor 130", "F reset 24", "F reset 31", "m on 2", "m on 6", "m off 31.5", "m off 33", "A 26", "A 31"]}
EXTRA = {"A with E_b=2.2e16": ["C (F contraction/F hot)", "C transition 4"], "A with C=1": [], "B": ["f"], "C": ["n scalars (integer)"]}
FITTED = {"before": {"V_DE": "H0", "c_de": "DE data", "x_s": "DE data", "f_mat": "z_eq", "g": "A_s", "delta": "n_s", "c_r": "phi_freeze position"},
          "after": {"V_DE": "H0", "c_de": "DE data", "x_s": "DE data", "B": "z_eq", "E_b (C=1) or C": "A_s", "delta": "n_s", "m": "phi_freeze position"}}
nb = len(COMMON["numbers"]) + len(BEFORE["numbers"])
na = len(COMMON["numbers"]) + len(AFTER["numbers"])
out = {"common": COMMON, "before": BEFORE, "after": AFTER, "extra_by_variant": EXTRA, "fitted": FITTED,
       "functions_before": len(COMMON["functions"]) + len(BEFORE["functions"]), "functions_after": len(COMMON["functions"]) + len(AFTER["functions"]),
       "numbers_before": nb, "numbers_after": {k: na + len(v) for k, v in EXTRA.items()},
       "numbers_without_window_edges": {"before": nb - 4, "after": na - 8},
       "fitted_numbers_before": len(FITTED["before"]), "fitted_numbers_after": len(FITTED["after"])}
print({k: v for k, v in out.items() if "functions_" in k or "numbers" in k})
save("f8_count.json", out)
