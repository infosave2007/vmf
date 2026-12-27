"""Half-energy time with an own halo: optical depth X=g^2 R/v (R m), local suppression 1/(1+X); uniform sphere and NFW c=4 with local radius. Halos that form when H=h Gamma. Self-interaction exponent. White noise. Black hole formulas."""
import os, json, math
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); MP = 2.435e18; UN = 2.2e16**2/MP; B = json.load(open(os.path.join(HERE, "..", "D3_clumps", "d6_clump_decay.json"))); S4 = json.load(open(os.path.join(HERE, "..", "D3_clumps", "d4_self.json"))); out = []
def X0(al, m, h, D=178.): y2 = 8*math.pi*al/math.sqrt(.75); Hm = h*al; g2 = y2*2*D*3*Hm**2*(MP/m)**2; return g2/(Hm*math.sqrt(D/2))      # g^2=y^2 2 rho/m^4; R/v=1/(H sqrt(D/2))
def half(ws, xs, s): return brentq(lambda t: s*sum(w*math.exp(-t/(1+x)) for w, x in zip(ws, xs))+(1-s)*math.exp(-t)-.5, 0, 1e9)/math.log(2)-1
def nfw(X, c=4., n=60):
    mu = lambda x: math.log(1+x)-x/(1+x); r = np.geomspace(1e-3, 1, n+1); m = np.array([mu(c*q) for q in r])/mu(c); w = np.diff(m); q = np.sqrt(r[1:]*r[:-1]); rho = c**3/3/mu(c)/(c*q*(1+c*q)**2); v = np.sqrt(np.array([mu(c*z) for z in q])/mu(c)/q); return w, X*rho*q/v
for b in B:
    al, m = b["alpha"], b["m_GeV"]; r = dict(m_GeV=m, label=b["label"], alpha=al)
    for h in (.67, 1., 2.7): X = X0(al, m, h); w, x = nfw(X); r["H/Gamma=%g" % h] = dict(X=X, uniform_all=100*half([1.], [X], 1.), nfw_90=100*half(w, x, .9), nfw_50=100*half(w, x, .5))
    r["builder"] = [b["global"]["half_time_change_percent_fast"], b["global"]["half_time_change_percent"]]; out.append(r); print("%.3g %s" % (m, b["label"]), {k: ({a: float("%.2g" % c) for a, c in v.items()} if isinstance(v, dict) else v) for k, v in r.items() if k[0] in "Hb"})
# alpha at which the uniform estimate reaches 10 percent, H=Gamma
e = {("%.3g" % m): brentq(lambda q: half([1.], [X0(10**q, m, 1.)], 1.)-.1, -24, -19) for m in (1.988, 7.156, 25.84)}; e = {k: 10**v for k, v in e.items()}; print("alpha for 10 percent, uniform", e)
# loop self-interaction: V=-(4/64pi^2) M^4 (ln(M^2/m^2)-1.5), M^2=y^2 d^2. Averaged potential W(A), nu=A dW'/A... growth rate of the fastest wave = (A/4)|d/dA (W'/A)|*... from omega(A) of the averaged motion: omega=1+W'(A)/A, mu=|A domega/dA|/2
def mu(yA, y2):
    th = (np.arange(4000)+.5)*2*math.pi/4000; W = lambda s: -np.mean((s*yA*np.cos(th))**4*(np.log((s*yA*np.cos(th))**2+1e-300)-1.5))*4/64/math.pi**2/y2; f = lambda s: (W(s*(1+1e-4))-W(s*(1-1e-4)))/(2e-4*s)/s/yA**2*1.; return abs((f(1+1e-3)-f(1-1e-3))/2e-3)/2          # field Y=y d, potential in units of Y: y^2 V1; mu() carries 1/y2, so the rate is mu*y^4
rows = []
for d in S4:
    if not d["dirac"] or d["label"] != "high": continue
    y = d["y"]; yA = d["y_delta0_over_m"]; q = float(mu(yA, y*y)*y**4); rows.append(dict(m_GeV=d["m_GeV"], mu_over_m_at_start=q, builder_max_over_H=d["rate_over_H_max"])); print("self-interaction, rate/m at the builder's first amplitude", rows[-1])
json.dump(dict(points=out, alpha_ten_percent=e, self_interaction=rows), open(os.path.join(HERE, "v8_global.json"), "w"), indent=0)
