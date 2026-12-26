"""One standard for all: a function is any chosen (not derived) function of a field, rate or law; a number is any constant in them, window edges included.
The Standard Model, the baryon source and the dark matter mass are left out on every side: no version has them."""
from common import save
EDGE = "[edge]"
COMMON = (["U(Psi)", "V(phi)", "F(phi)"], ["E_b", "delta0", "x_s", "P", "V_ek", "alpha_well", "c_de", "V_DE", "g2", "g3", "g4", "delta (tilt)", "floor 130", "F reset 24"+EDGE, "F reset 31"+EDGE])
V478 = (["source rate c phidot^2", "gate S(theta)", "modulation 1+g chi", "damping rate window of chi", "mass window of chi"],
        ["c_r", "f_mat", "H_sw", "power 3/4", "g", "damping 30 H0", "mass 30 H0", "window 24"+EDGE, "window 33"+EDGE])
CB = (["m(phi)", "A(phi)", "form of W in chi", "law Gamma(phi)"],
      ["alpha", "B", "m", "chi_0", "C contraction factor", "C edge 4"+EDGE, "m on 2"+EDGE, "m on 6"+EDGE, "m off 31.5"+EDGE, "m off 33"+EDGE, "A 26"+EDGE, "A 31"+EDGE])
MICRO = ([], [])        # dressed coupling sqrt(F)(chi-A) O replaces law Gamma(phi) one to one; alpha becomes the coupling constant
M2 = ([f for f in CB[0] if f != "A(phi)"], [x for x in CB[1] if not x.startswith("A ") and x != "chi_0"]+["eps (step per cycle)"])
def cnt(x): n = COMMON[1]+x[1]; return dict(functions=len(COMMON[0])+len(x[0]), numbers=len(n), numbers_without_edges=sum(EDGE not in a for a in n))
FIT = {"V4+V7+V8": ["V_DE:H0", "c_de:DE", "x_s:DE", "f_mat:z_eq", "g:A_s", "delta:n_s", "c_r:freeze point"], "variant C": ["V_DE:H0", "c_de:DE", "x_s:DE", "B:z_eq", "C:A_s", "delta:n_s", "P:freeze point"]}
out = {"standard": __doc__, "common": COMMON, "V4+V7+V8": V478, "C": CB, "C with M2": M2, "count": {"V4+V7+V8": cnt(V478), "variant C": cnt(CB), "variant C with symmetry M2": cnt(M2)}, "fitted": FIT, "fitted_count": {k: len(v) for k, v in FIT.items()}}
if __name__ == "__main__": print(out["count"], out["fitted_count"]); save("c6_count.json", out)
