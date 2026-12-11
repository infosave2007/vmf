#!/usr/bin/env python3
"""Task L, check 4 (COMPUTED_HERE, information for the next agent, not a new candidate):
critical (extremal) mass for characteristic functions that ARE available in the 4D action of arXiv:2509.19016
(no psi^2 term), with l = 2.2017 km, compared with Hayward (needs the psi^2 term; only arXiv:2602.16773 has it).
Horizon: r^2 psi = 1, h(psi) = 2GM/r^3  =>  2GM/l = y^(-3/2) hh(y), y = l^2 psi in (0,1); M_cr = min over y."""
import json
import mpmath as mp
mp.mp.dps = 30
L, GM = mp.mpf("2.2017"), mp.mpf("1.476625")
towers = {
 "Hayward h=psi/(1-l^2 psi) [c_n=1, needs n=2]": lambda y: y/(1-y),
 "Hayward without n=2: h=psi/(1-l^2 psi)-l^2 psi^2 [c_2=0, c_n=1 n>=3]": lambda y: y/(1-y)-y**2,
 "paper example (51)-(53): h=psi/sqrt(1-l^4 psi^2)": lambda y: y/mp.sqrt(1-y**2),
}
out = {}
for name, hh in towers.items():
    mu = lambda y: y**mp.mpf(-1.5)*hh(y)
    y0 = mp.findroot(lambda y: mp.diff(mu, y), 0.4)
    Mcr_km = mu(y0)*L/2
    # leading exterior correction: f = 1 - 2M/r + ...
    out[name] = {"y_ext": float(y0), "r_ext_km": float(L/mp.sqrt(y0)), "M_cr_km": float(Mcr_km), "M_cr_Msun": float(Mcr_km/GM),
                 "core": "f -> 1 - r^2/l^2 (pole of h at y = 1), l^4 K(r=0) = 24"}
out["paper_formula_Mcr (56) for example: 3^(3/4)/2^(3/2) l"] = float(mp.mpf(3)**mp.mpf(0.75)/mp.mpf(2)**mp.mpf(1.5)*L/GM)
json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1)
print(json.dumps(out, indent=1))
