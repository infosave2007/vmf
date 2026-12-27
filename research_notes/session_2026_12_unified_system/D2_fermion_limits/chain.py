"""delta -> N N -> plasma. Exact momentum history of N: every production time is one bin, E^2=M^2+(p0 a'/a)^2, decay rate Gamma_N M/E. Units: G=Gamma_delta of the reference; temperature through g*=10.75 (below 100 MeV)."""
import math, functools
import numpy as np
from hnl import MPL
GMIN = 3*math.sqrt(math.pi**2*10.75/90)*(5.96e-3)**2/MPL    # GeV
def T_of(rho_r): return (30*rho_r/math.pi**2/10.75)**.25
def run(Gx, GN, boost, fstart=300., h=.01, T_end=.5e-3, inst=False):
    """Gx, GN in GeV; boost=m/(2 M_N). Returns T (GeV), rho_delta, rho_N, rho_r"""
    g0 = boost; H0 = fstart*max(Gx, 0.); rx = 3*(H0*MPL)**2; rr = 1e-3*rx; la = 0.; out = []; P = []; m = 1.   # number of delta: rx/m
    # bins: comoving number (a^3 n), a', survival folded in
    num = np.zeros(6000); ap = np.zeros(6000); k = 0; a = 1.; H = math.sqrt((rx+rr)/3)/MPL; rN = 0.
    while True:
        a2 = a*math.exp(h); dt = h/H; dec = math.exp(-Gx*dt); r1 = rx*(a/a2)**3*dec; made = rx*(1-dec)      # energy released by delta
        s = 0.; 
        if inst: s = made
        else:
            # existing bins, middle of the step
            am = a*math.exp(h/2); q = math.sqrt(max(1-1/g0**2, 0.)); c = num[:k]; e = np.sqrt(1/g0**2+(q*ap[:k]/am)**2)   # E/(m/2)
            x = GN*dt/g0/e; d = c*(1-np.exp(-x)); s = float(np.sum(d*e))/am**3; num[:k] = c-d
            # new bin
            y = GN*dt/g0; f = (1-math.exp(-y))/y if y > 1e-9 else 1.; s += made*(1-f); num[k] = made*f*a**3; ap[k] = am; k += 1
            e2 = np.sqrt(1/g0**2+(q*ap[:k]/a2)**2); rN = float(np.sum(num[:k]*e2))/a2**3
        rr = (rr+s*math.exp(0))*math.exp(-4*h); rx = r1; a = a2; H = math.sqrt((rx+rr+rN)/3)/MPL; T = T_of(rr); out.append((a, T, rx, rN, rr, H))
        if T < T_end or k > 5900 or len(out) > 9000: return np.array(out)
def ratio(o, T): return np.exp(np.interp(-math.log(T), -np.log(o[-1500:, 1]), np.log(np.maximum((o[-1500:, 2]+o[-1500:, 3])/o[-1500:, 4], 1e-300))))
TG = np.array([3., 2.5, 2., 1.7, 1.5, 1.2, 1.])*1e-3
@functools.lru_cache(None)
def ref(G=GMIN): o = run(G, 1., 1., inst=True); return tuple(ratio(o, T) for T in TG)
def passes(Gx, GN, boost, G=GMIN):
    o = run(Gx, GN, boost); R = np.array(ref(G)); return float(np.max(np.log(np.array([ratio(o, T) for T in TG])/R)))
def GN_min(Gx, boost, G=GMIN):
    """smallest rest width of N in units of G; None if even instant decay fails"""
    f = lambda l: passes(Gx, G*10**l, boost, G); lo, hi = -.3, 3.5
    if f(hi) > 0: return None
    while f(lo) < 0:
        lo -= .5
        if lo < -3: return 10**lo
    for _ in range(13):
        c = (lo+hi)/2; lo, hi = (lo, c) if f(c) < 0 else (c, hi)
    return 10**hi
