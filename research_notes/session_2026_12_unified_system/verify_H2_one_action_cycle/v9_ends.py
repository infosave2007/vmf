import sys, json; sys.dont_write_bytecode = True
from vmod import *
st = fits()["pd_dovekie_d1"]; out = {}
for c in (.1, 1., 1.2):
    U, I = tune(st, chi0=c, m={.1: 1.9e-9}.get(c, 1.6e-11)); N1 = dN(U, I, names=("radiation",))["N1"]
    def g(l):
        V, J = tune(st, Eb=math.exp(l), chi0=c, m=U.m); return math.log(spectrum(V, J, V.cyc(J["phase"], c))["P"]*N1**2/2.1e-9)
    out[c] = {"N1": N1, "E_b_GeV_C1": math.exp(brentq(g, math.log(1.5e15), math.log(1.2e16), xtol=1e-4)), "ratio_power_at_2.2e16": 2.4036e-7*N1**2/2.1e-9}; print(c, out[c], flush=True)
json.dump(out, open("v9_ends.json", "w"), indent=1)
