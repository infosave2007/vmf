"""V1, V2, V9. Mode problem h=M sx + a(t) O + k sz, splitting 2w. O=sy for P (a=y delta), sx for S, sz for D (a=-deltadot/f). Dirac: 2 int d3k/(2pi)^3 two-level systems.
Loss to N under a prescribed oscillation, no backreaction; m=1."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, mpmath as mp
from scipy.special import jv
HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi; out = {}
beta = lambda M: math.sqrt(max(1-4*M*M, 0))
# golden rule: |<+|O|->|^2 = 1 (P), (k/w)^2 (S), (M/w)^2 (D); energy per time = m * int k^2dk/pi^2 * (2 pi a0^2/4) |.|^2 delta(2w-m)
def golden(M, ch):
    k = beta(M)/2; me = {"P": 1., "S": (2*k)**2, "D": (2*M)**2}[ch]; return (1/pi**2)*(k*.5)*.5*(2*pi/4)*me/.5        # per a0^2/2 = energy of delta in units y^2 or 1/f^2
out["golden_over_formula"] = {str(M): dict(P=golden(M, "P")/(beta(M)/8/pi), S=golden(M, "S")/(beta(M)**3/8/pi), D=golden(M, "D")/(M*M*beta(M)/2/pi)) for M in (.1, .25, .4, .45)}
def bloch(M, a, k, ax, T, dt):
    """RK4 on spin vector ds/dt=2 B x s, prescribed a(t); returns energy of N per mode at times"""
    B = lambda t: np.array([M+0*k+(a(t) if ax == 0 else 0), 0*k+(a(t) if ax == 1 else 0), k+(a(t) if ax == 2 else 0)])
    f = lambda t, s: 2*np.cross(B(t), s, axis=0); s = -B(0.)/np.sqrt((B(0.)**2).sum(0)); n = int(round(T/dt)); w = np.hypot(k, M); E = []; tt = []
    for i in range(n):
        t = i*dt; a1 = f(t, s); a2 = f(t+dt/2, s+dt/2*a1); a3 = f(t+dt/2, s+dt/2*a2); a4 = f(t+dt, s+dt*a3); s = s+dt/6*(a1+2*a2+2*a3+a4)
        if i % 10 == 9: E.append(M*s[0]+k*s[2]+w); tt.append(t+dt)
    return np.array(tt), np.array(E)
rows = []
for ch, ax in (("P", 1), ("S", 0), ("D", 2)):
    for M in (.1, .25, .45, .6):
        T = 60*pi if M == .45 else 30*pi; k = np.arange(.0025, 2.2, .005); a0 = 2e-3; ph = (lambda t: a0*math.sin(t))       # a=0 at t=0
        tt, E = bloch(M, ph, k, ax, T, .05); e = E@(k*k/pi**2*.005); i = tt > T/3; sl = np.polyfit(tt[i], e[i], 1)[0]/(a0*a0/2); th = {"P": beta(M)/8/pi, "S": beta(M)**3/8/pi, "D": M*M*beta(M)/2/pi}[ch]
        rows.append(dict(channel=ch, M=M, rate=sl, formula=th, ratio=sl/th if th else None)); print(rows[-1], flush=True)
out["mode_run"] = rows
# pole of the propagator on the second sheet; subtraction at W=0 as in the builder's mode test
def pole(y, M):
    def S(W):       # Sigma: W^2 -1 + S=0; closed form with one subtraction at 0 (static term removed), log part finite: cutoff K=3 sharp as in his grid
        K = 3.; g = lambda k: 4*mp.sqrt(k*k+M*M)/(4*(k*k+M*M)-W*W)-1/mp.sqrt(k*k+M*M); kp = beta(M)/2
        re = mp.quad(lambda k: g(k)*k*k/mp.pi**2, [0, kp+.15j, 2*kp, K]); return y*y*re          # contour above the pole of real k = second sheet for Im W<0
    W = mp.findroot(lambda W: W*W-1+S(W), mp.mpc(1, -y*y/16/pi)); return W
for y, M in ((.5, .25), (.25, .25), (.05, .25), (.5, .02), (.5, .45)):
    W = pole(y, M); r = abs(2*float(W.imag))/(y*y*beta(M)/8/pi); out.setdefault("pole", []).append(dict(y=y, M=M, reW=float(W.real), width_over_formula=r, width_over_formula_with_shifted_mass=abs(2*float(W.imag))/(y*y*math.sqrt(max(float(W.real)**2-4*M*M, 0))/8/pi))); print(out["pole"][-1], flush=True)
# D, first order in M^2: quasi-static crossings give 16 theta/(3 pi); Bessel sum by own derivation
gD = lambda th: sum(n**3*jv(n, 2*th)**2 for n in range(1, int(2*th+40)))/th**2
out["D_enhancement"] = {str(t): dict(bessel=float(gD(t)), crossings=16*t/3/pi) for t in (1., 3., 30., 300.)}
rows = []
for th, M in ((3., .02), (10., .01)):
    k = np.arange(.005, 2*th+4, .01); tot = 0; T = 12*pi
    for r in (1, -1): tt, E = bloch(M, lambda t: -r*th*math.sin(t), k, 2, T, min(.02, .2/(2*th+4))); tot = tot+E@(k*k/pi**2/2*.01)
    j = [int(np.argmin(abs(tt-i*pi))) for i in range(3, 12)]; sl = np.polyfit(tt[j], tot[j], 1)[0]; rows.append(dict(theta=th, M=M, measured=sl/(M*M*th*th/4/pi), bessel=float(gD(th)))); print(rows[-1], flush=True)
out["D_mode_run"] = rows
json.dump(out, open(os.path.join(HERE, "v1_width.json"), "w"), indent=0, default=float); print(out["golden_over_formula"], out["D_enhancement"])
