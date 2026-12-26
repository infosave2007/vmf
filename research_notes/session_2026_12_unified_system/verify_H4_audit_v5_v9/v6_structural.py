"""A6: is p=1 a structural point? Scaling contraction V=-V0 exp(-c phi), eps=c^2/2>3: a=(-t)^(1/eps), V=-(3eps-... )/t^2.
z^2=a^2|V|^p in conformal time; z''/z=(nu^2-1/4)/tau^2; n_s=4-2 nu for the growing chi mode."""
import json, sympy as sp
T, e, p = sp.symbols("T epsilon p", positive=True)      # T=-t
a = T**(1 / e); V = (3 - e) / e**2 / T**2               # Friedmann + Raychaudhuri: H=-1/(eps T), V=(3-eps)H^2
phid2 = 2 / e / T**2
ok = [sp.simplify(3 * (1 / (e * T))**2 - phid2 / 2 - V), sp.simplify(sp.diff(-1 / (e * T), T) * -1 + phid2 / 2)]
z = a * T**(-p)                                          # sqrt(a^2 |V|^p) up to a constant
d = lambda f: a * -sp.diff(f, T)                         # d/dtau
tau2 = (T / a / (1 - 1 / e))**2                          # tau=-int dT/a
A = sp.simplify(d(d(z)) / z * tau2)
nu = sp.sqrt(sp.factor(sp.simplify(A + sp.Rational(1, 4))))
r = {"background_residuals": [str(q) for q in ok], "z''/z*tau^2": str(sp.factor(A)), "at_p=1": str(sp.simplify(A.subs(p, 1))), "dn_s/dp_at_p=1": str(sp.simplify(sp.diff(4 - 2 * sp.sqrt(A + sp.Rational(1, 4)), p).subs(p, 1))),
     "meaning": "p=1 gives z''/z=2/tau^2 and n_s=1 for every eps; the tilt 0.0135 at p=1 is the drift of the slope of the Gaussian trough"}
print(json.dumps(r, indent=1)); json.dump(r, open("v6_structural.json", "w"), indent=1)
