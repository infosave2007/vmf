"""One set of functions for background, noise and penalty. Background and joint fit: C1_background_quanta/cfit.py (smooth F). Noise engine: verify_C2_noise/vn.py and w3_grid.py, fed with that background; second engine C2_noise/nmodes.py."""
import os, sys, json, math
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "C1_background_quanta"))
import cfit
from cfit import *
sys.path.insert(1, os.path.join(ROOT, "verify_C2_noise"))
import vn, w3_grid as w3
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); RAT = math.sqrt
assert vbg.Uni is UC
BASE = "pd_dovekie_d1"; LIT5, STR10 = 5e-3, None
SP = {}; 
def spec(edge, E=2.2e16):
    if (edge, E) not in SP: SP[edge, E] = Spec(edge, E)
    return SP[edge, E]
def bg(m, al, fit=BASE, lab=MAIN, chi0=.5, extra=None, C=190., full=True):
    """joint solution; extra: other keywords of the solver (switch-off window etc.)"""
    sh = {**SHAPES[lab], **(extra or {})}; return cfit.solve(FITS[fit], m, al, sh, q_of_C(lab), spec(SHAPES[lab]["edge"]), chi0=chi0, C=C, full=full)
class Noise(w3.Noise):
    """as w3_grid.Noise, but C and delta come from the joint solution and A_s is not renormalised"""
    def __init__(s, U, I, dl, N1, kmin=1e-3):
        s.U, s.I = U, I; rel = vn.release(U, I); s.a = a = vn.After(U, I, rel, dl); s.H0 = H0 = a.H0
        s.As = N1**2*a.massless(a.pivot()); s.nm = 1.; s.W = (U.off[1]-U.off[0])/rel["v"]*H0; s.T = a.T/H0; s.m0 = U.m/H0; s.k2 = a.k2()/H0
        s.kl = np.geomspace(kmin, 3, 40); s.M = np.array([a.tr(k*H0) for k in s.kl])*[1., H0]
        g = np.concatenate([[3., 6., 20., 60., 200., 1e3, 1e4], np.geomspace(1e5, s.k2, 14)]); s.kh = np.geomspace(3, s.k2, 260)
        P = [a.massless(k*H0) for k in g]; s.Ph = np.exp(np.interp(np.log(s.kh), np.log(g), np.log(P))); s.pre = a.hb*H0**2*np.exp(-a.l0)/2/math.pi**2
    def total(s, al, law="m", kind="quintic"):
        if law == "closed":           # channel closed below m(phi)=2m/3: occupation frozen at n_BE(2m/3), zero when m0>>T
            r = s.rms(al, kind=kind, bath=False); return dict(vacuum=r["vacuum"], total=r["vacuum"], thermal_occupation=math.exp(-min(2*s.m0/3/s.T, 700)))
        return s.rms(al, law=law, kind=kind)
def aedge(N, law, kind, lim=.05, lo=-32., hi=-6.):
    f = lambda q: math.log(N.total(10**q, law, kind)["total"]/lim)
    if f(lo) > 0: return None
    if f(hi) < 0: return 10**hi
    return 10**brentq(f, lo, hi, xtol=.02)
def a_of_T(m, T, E=2.2e16): return 10**brentq(lambda q: math.log(T_dec(m, 10**q, E)/T), -45, 5)
def strip(m, E=2.2e16):
    """lower edges (5 MeV literal; published limit Gamma>4.77e-23 GeV) and upper edge T_dec=m"""
    return a_of_T(m, 5e-3, E), 4.77e-23/MASS(m, E), a_of_T(m, MASS(m, E), E)
LAWS = [("m", "quintic"), ("m", "septic"), ("m", "smooth"), ("m", "cubic"), ("m3", "quintic"), ("m3", "septic"), ("closed", "quintic"), ("closed", "septic"), ("fermi", "quintic"), ("fermi", "septic"), ("fermi", "smooth")]
def save(name, d): json.dump(d, open(os.path.join(HERE, name), "w"), indent=0, default=float)
def slim(x): return {k: slim(v) for k, v in x.items()} if isinstance(x, dict) else [slim(v) for v in x] if isinstance(x, (list, tuple)) else x if isinstance(x, (bool, str, int)) or x is None else float("%.6g" % x)
