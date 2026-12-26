"""Recount with the inputs that the builder's own surviving channel (neutral fermion, dressed coupling) adds. Same standard as c6: function = chosen function, number = chosen constant."""
from p0 import *
base = {"V4+V7+V8": (8, 24, 20), "C, law Gamma(phi)": (7, 27, 20)}        # recounted by hand from the lists in c6_count.json
# functions of V478 beyond the common three: source rate, gate, modulation, damping window, mass window = 5; numbers 15 common + 9
add = {"psi mass": (0, 1, 1), "psi mixing with leptons (its decay)": (0, 1, 1), "counterterm that cancels hbar m(phi)^4 on and off (function of phi)": (1, 0, 0), "how A(phi) returns from chi_0 to 0 at phi=P (coupling is on there, W is not)": (0, 2, 0)}
t = tuple(sum(x) for x in zip(base["C, law Gamma(phi)"], *add.values())); o = dict(base=base, added=add, C_with_the_fermion_channel=t); print(o); save("p8_count.json", o)
