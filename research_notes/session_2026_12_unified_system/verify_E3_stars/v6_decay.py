"""Decay inside a star. (a) one passage of y delta through zero, two-level problem i c' = (G sin t sz + kappa sx) c in units of 1/m, against exp(-pi kappa^2/G); (b) rate if every N leaves at once: 4 states, two passages per period, energy per N between (2/pi) G and G."""
import json, math, numpy as np
from scipy.integrate import solve_ivp
def P(G, kap):
    f = lambda t, y: -1j*np.array([G*math.sin(t)*y[0]+kap*y[1], kap*y[0]-G*math.sin(t)*y[1]])
    a = math.pi/2; e = lambda t: np.linalg.eigh(np.array([[G*math.sin(t), kap], [kap, -G*math.sin(t)]]))[1]; s = solve_ivp(f, (-a, a), e(-a)[:, 0].astype(complex), method="DOP853", rtol=1e-9, atol=1e-11); return float(abs(np.vdot(e(a)[:, 1], s.y[:, -1]))**2)
out = dict(passage=[dict(G=G, x=x, direct=P(G, math.sqrt(x*G)), formula=math.exp(-math.pi*x)) for G in (30., 1e3, 1e4) for x in (.05, .3, 1.)])
q = lambda e: e*4/(2*math.pi)**3*(1/math.pi)*2*8*math.pi/.866          # dM/dt/M in units of sqrt(y delta/m) Gamma; rho=m^2 delta^2/2, y^2=8 pi alpha/0.866
out["coefficient_max"] = q(1.); out["coefficient_mean_energy"] = q(2/math.pi); print(json.dumps(out)); json.dump(out, open("v6_decay.json", "w"), indent=0)
