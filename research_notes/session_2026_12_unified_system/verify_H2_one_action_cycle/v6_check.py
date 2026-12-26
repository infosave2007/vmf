"""Analytic control of the chi quanta: a frozen wave that re-enters in kination, chi=chi_0 J0(k eta), gives n=2 chi_0^2/(sqrt3 pi)."""
import sys, json; sys.dont_write_bytecode = True
from v6_quanta import *
U, I = tune(st, chi0=.5); U.C = 1.; o = U.cyc(I["phase"], .5); r = []
for k in (1e-3, 3e-3, 1e-2, 3e-2):
    U.dl = .0104; n = number(U, o, k, True, late=1000.); P = chi_power(U, I, o, k, .0104); an = 2*2*math.pi**2*P/hb0/k**3/math.sqrt(3)/math.pi if (hb0 := (2.2e16/MPL)**4) else 0
    r.append(dict(k=k, n_code=n, n_analytic=an, P_chi=P)); print(r[-1])
json.dump(r, open("v6_check.json", "w"), indent=1, default=float)
