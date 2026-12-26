"""chi resolved around the moving minimum A(phi): residual amplitude against m/H0 without friction, and with Gamma=0.3 m."""
import sys, json; sys.dont_write_bytecode = True
from vmod import *
st = fits()["pd_dovekie_d1"]; U, I = tune(st, chi0=.5); o = U.cyc(I["phase"], .5, trace=True); L = o["late"].sol; R, M = o["R"], o["M"]; H0 = I["H0"]; out = []
a, b = brentq(lambda n: L(n)[0]-25.5, 60, 68.3), brentq(lambda n: L(n)[0]-31.4, 60, 68.3)
def bg(n):
    p, pi = L(n); a3 = math.exp(3*n); G, Gp = U.G(p); v = pi/a3/G; rho = G*v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M/a3; return p, v, U.H(rho)
# clock: s with ds=m dt is stiff-free only for moderate m; variables y=chi-A, u=ydot/m
for al in (0., .3):
    for q in (25., 50., 100., 200., 400.):
        m = q*H0
        def f(n, Y):
            p, v, H = bg(n); r = ramp(p, *U.Aw, U.S); lp = U.lnF(p)[1]; F = math.exp(U.lnF(p)[0]); chid = Y[1]*m
            return [chid/H, (-(3*H+al*m+lp*v)*chid-m*m*(Y[0]-U.Aend*r[0]))/m/H]
        s = solve_ivp(f, (a, b), [0., 0.], method="DOP853", rtol=1e-11, atol=1e-15); p, v, H = bg(b); amp = math.hypot(s.y[0, -1]-.5, s.y[1, -1])
        F = math.exp(U.lnF(p)[0]); out.append({"m_over_H0": q, "Gamma_over_m": al, "residual_over_chi0": amp/.5, "energy_over_rho": F*m*m*amp**2/2/(3*H*H)}); print(out[-1], flush=True)
json.dump(out, open("v7_pinned.json", "w"), indent=1, default=float)
