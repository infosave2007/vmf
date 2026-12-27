"""V3, V4. Large amplitude in P and Pauli blocking. m=1."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi; out = {}; UPL = (2.2e16/2.435e18)**2
def rk(M, a, k, t0, t1, dt, s=None, ka=lambda t: 1.):
    B = lambda t: np.array([M+0*k, a(t)+0*k, k*ka(t)]); f = lambda t, s: 2*np.cross(B(t), s, axis=0)
    if s is None: s = -B(t0)/np.sqrt((B(t0)**2).sum(0))
    n = int(math.ceil((t1-t0)/dt)); h = (t1-t0)/n
    for i in range(n): t = t0+i*h; p = f(t, s); q = f(t+h/2, s+h/2*p); r = f(t+h/2, s+h/2*q); u = f(t+h, s+h*r); s = s+h/6*(p+2*q+2*r+u)
    b = B(t1); w = np.sqrt((b*b).sum(0)); return (1+(s*b).sum(0)/w)/2, w, s
# half period from maximum to maximum, vacuum at the start (N assumed gone at every maximum): largest possible loss
rows = []
for Q in (.3, 1., 3., 10., 30., 100., 300.):
    M = .25; K = 5*math.sqrt(max(Q, 1))+1.5; k = (np.arange(500)+.5)*K/500; n, w, _ = rk(M, lambda t: Q*math.cos(t), k, 0., pi, min(.01, .06/(Q+2))); c = k*k/pi**2*K/500; pairs = c@n; lz = Q**1.5/4/pi**3*math.exp(-pi*M*M/Q); loss = c@(2*w*n)/(Q*Q/2)/pi        # rate in units y^2 m
    rows.append(dict(Q=Q, pairs=pairs, pairs_over_LZ=pairs/lz, rate_over_y2=loss, rate_over_perturbative=loss*8*pi/math.sqrt(1-4*M*M), sqrtQ_over_pi4=math.sqrt(Q)/pi**4)); print(rows[-1], flush=True)
out["half_period_with_reset"] = rows
# cosmology: extra depth of decay from y delta>m, matter era, H from 1/3 m downwards, delta0 at H=m/3
z = []
for mc, al in ((1e-14, 2.9e-20), (1.3e-13, 3.9e-19), (1e-14, 2.4e-23)):
    y = math.sqrt(8*pi*al); Q0 = y*.5/(mc*UPL); g = 1.5*math.sqrt(Q0)/pi**4*y*y; L = np.linspace(0, 2/3*math.log(Q0), 4000); tau = np.trapezoid(1.5*g*np.exp(-.75*L)*3*np.exp(1.5*L), L); z.append(dict(m=mc, alpha=al, Q0=Q0, extra_depth_of_decay=tau, efolds_with_Q_above_1=L[-1], depth_when_Q_is_1=al*3*math.exp(1.5*L[-1])))
out["cosmology_upper_bound"] = z; print(z)
# passage of a mode through resonance with blocking
rows = []
for M, Q, H in ((.25, .02, 1e-3), (.25, .01, 3e-4), (.25, .02, 3e-4), (.45, .005, 3e-4), (.1, .012, 3e-4)):
    b = math.sqrt(1-4*M*M); T = ((1.4)**1.5-1)/1.5/H; k = b/2*np.linspace(1.12, 1.24, 24); ka = lambda t: (1+1.5*H*t)**(-2/3); n, w, _ = rk(M, lambda t: Q/(1+1.5*H*t)*math.cos(t), k, 0., T, .06, ka=ka)
    A = k/(b/2); f0 = pi/2*(Q*A**-1.5)**2/(H*A**-1.5)/b**2; rows.append(dict(M=M, Q=Q, H=H, f0=float(f0.mean()), measured=float(n.mean()), coherent=float((1-np.exp(-f0)).mean()), ratio=float(n.mean()/(1-np.exp(-f0)).mean()), incoherent=float(((1-np.exp(-2*f0))/2).mean()))); print(rows[-1], flush=True)
out["passage"] = rows
# e-folds at fixed radiation density; c=alpha M_Pl/m; units m=1, M_Pl=1/c... H^2=rho/3 with rho in m^2 M_Pl^2
def N(c, b, blocked=1, maj=1.):
    """Gamma=eps*b (eps small, scale free); f0=24 pi^2 (Gamma/m)(H/m)(M_Pl/m)^2 rho_chi/(3H^2)/b^3 -> with G=Gamma: 24 pi^2 c^2 b^2 (H/Gamma) x/b^3"""
    def f(n, y): X, R, tau = y; rc = math.exp(-tau-3*n); r = R*math.exp(-4*n); H = math.sqrt((rc+r)/3); f0 = maj*24*pi**2*c*c/b*H*rc/(rc+r); g = -math.expm1(-f0)/f0 if blocked and f0 > 1e-12 else 1.; return [0, g*rc*math.exp(4*n)/H, g/H]
    e = lambda n, y: y[2]-50
    e.terminal = True; r = solve_ivp(f, (-6, 40), [1., 0., 0.], method="LSODA", rtol=1e-10, atol=1e-14, events=e); return math.log(r.y[1, -1])/4
dN = lambda c, b, maj=1.: N(c, b, 1, maj)-N(c, b, 0)
out["alpha_MPl_over_m_for_dN_0p1"] = {str(b): dict(Dirac=brentq(lambda c: dN(c, b)-.1, .005, .5), Majorana=brentq(lambda c: dN(c, b, 2.)-.1, .005, .5)) for b in (math.sqrt(1-4*.01), math.sqrt(.75), math.sqrt(1-4*.45**2))}
out["dN_at_loop_limit_0p0353"] = dN(.0353, math.sqrt(.75)); print(out["alpha_MPl_over_m_for_dN_0p1"], out["dN_at_loop_limit_0p0353"])
json.dump(out, open(os.path.join(HERE, "v3_large.json"), "w"), indent=0, default=float)
