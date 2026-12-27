"""V6. Own mode equation with a leftover mass mu: d chi/dphi=Pi/(a^3 F v), d Pi/dphi=-(k^2/a^2+mu^2) a^3 F chi/v, k physical at the release (a=1), all in H_0.
Start: heavy vacuum taken through the end of the mass window (quintic law, m=10 m0 z^3). The squeezing left by the window is kept at every k and mu. argv: tag"""
import os, sys, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1]; b = np.load(os.path.join(os.environ["UNI_SCRATCH"], "work_verify_d_law", "bg_%s.npz" % tag)); pi = math.pi
p, H0 = b["p"], float(b["H0"]); v = np.exp(b["lv"])/H0; h, n = b["h"], b["n"]; L = b["lF"]-b["lF"][0]; bg = CubicSpline(p, np.array([np.log(v), n, L]).T); R = np.maximum(abs(h), abs(h+b["lFp"]*v/2)); R = np.maximum.accumulate(R)
wn = (10*float(b["m0"])/float(b["W"])**3)**.25; k2 = float(b["k2"]); pre = float(b["hb"])*H0**2*math.exp(-b["lF"][0])/2/pi**2
def quench(x2):
    """u''+(s^6+x2)u=0 from s0 to 0; returns uu, vv, uv in units of wn"""
    s0 = (3000.)**.25 if x2 < 100 else 0; w = lambda s: math.sqrt(max(s**6+x2, 1e-300)); w0 = w(s0); d = 3*s0**5/w0
    y = solve_ivp(lambda t, y: [y[2], y[3], -((s0-t)**6+x2)*y[0], -((s0-t)**6+x2)*y[1]], (0, s0), [1., 0., d/2/w0, -w0], method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]/math.sqrt(2*w0); return y[0]**2+y[1]**2, y[2]**2+y[3]**2, y[0]*y[2]+y[1]*y[3]
XG = np.geomspace(1e-4, 9., 60); QG = np.array([quench(x*x) for x in XG]); FG = XG*QG[:, 0]+QG[:, 1]/XG; q0 = quench(0.)
def fac(x): return float(q0[0]*x+q0[1]/x) if x < XG[0] else 1. if x > XG[-1] else float(np.interp(math.log(x), np.log(XG), FG))
def run(k, m2, i, y0):
    def f(q, y): lv, e, l = bg(q); a = math.exp(-3*e-l-lv)*sc; g = (k*k*math.exp(e+l-lv)+m2*math.exp(3*e+l-lv))/sc; return [a*y[1], -g*y[0], a*y[3], -g*y[2]]
    sc = max(math.sqrt(abs(k*k*math.exp(-2*n[i])+m2)), .02)*math.exp(L[i]+3*n[i]); y0 = np.array(y0)/[1, sc, 1, sc]; r = solve_ivp(f, (p[i], p[-1]), y0, method="LSODA", rtol=1e-8, atol=1e-11*np.abs(y0).max()).y[:, -1]; return r[0], r[2]
def power(k, mu, sq=True):
    m2 = mu*abs(mu); w = np.sqrt(np.maximum(k*k*np.exp(-2*n)+m2, 0)); ok = w > 200*R
    if ok[0]:
        i = len(p)-1 if ok.all() else max(int(np.argmin(ok))-1, 0); A = 1/math.sqrt(2*w[i])*math.exp(-L[i]/2-1.5*n[i]); g = (h[i]*1.5+b["lFp"][i]*v[i]/2); B = -w[i]*A*math.exp(3*n[i]+L[i]); Cc = -g*A*math.exp(3*n[i]+L[i]); f = fac(w[0]/wn) if sq else 1.
        if i > len(p)-3: return pre*k**3*A*A*f
        x, y = run(k, m2, i, [A, Cc, 0., B]); return pre*k**3*(x*x+y*y)*f
    x, y = run(k, m2, 0, [1., 0., 0., 1.]); u = quench((k*k+m2)/wn**2) if (k*k+m2)/wn**2 > 1e-12 else q0; return pre*k**3*(x*x*u[0]/wn+y*y*u[1]*wn+2*x*y*u[2])
KN = np.concatenate([np.geomspace(1e-3, 60, 80), np.geomspace(60, k2, 60)[1:]])
def spread(mu, sq=True):
    P = np.array([np.mean([power(k*z, mu, sq) for z in ((.98, 1.02) if k > 1 else (1.,))]) for k in KN]); return math.sqrt(np.trapezoid(P, np.log(KN)))/.5, float(KN[int(np.argmax(P))])
out = dict(tag=tag, m=float(b["m"]), wn_over_H0=wn, k2=k2, C4_engine_vacuum=float(b["vac"]), rows=[])
for mu in (-.03, -.02, -.0145, -.01, 0., .01, .1, 1., 10., 1e3, 1e6, 1e10, 1e25):
    s, kp = spread(mu); s0 = spread(mu, False)[0]; out["rows"].append(dict(mu=mu, scatter=s, scatter_without_squeezing=s0, k_peak=kp)); print(out["rows"][-1], flush=True)
q = {}; av = lambda k, mu: np.mean([power(k*z, mu) for z in (.97, .985, 1., 1.015, 1.03)])
for mu in (0., 1e28, 5e28, 8e28, 1e29, 2e29, 3e29, 1e30, 1e31, 1e32): q["%g" % mu] = dict(l2=av(k2, mu), l10=av(5*k2, mu), l200=av(100*k2, mu), pivot=av(float(b["kpiv"]), mu))
out["power"] = q; print(q)
# constant source: d Pi/dt=a^3 sqrt(F) J, from rest at the release
e = np.exp(3*n+L/2-np.log(v)); I1 = np.concatenate([[0], np.cumsum((e[1:]+e[:-1])/2*np.diff(p))]); G = I1*np.exp(-3*n-L-np.log(v)); shift = np.trapezoid(G, p)*math.exp(-b["lF"][0]/2); H0G = float(b["h_"])*2.1332e-42
out["constant_source_max_GeV3"] = .025/shift*2.435e18*H0G**2; print(out["constant_source_max_GeV3"])
json.dump(out, open(os.path.join(HERE, "v5_residual_%s.json" % tag), "w"), indent=0, default=float)
