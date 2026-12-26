"""Shared pieces: alpha-consistent background points of variants A, B, C and the state at the release of chi."""
import sys, os, json, math
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify_H2_one_action_cycle"))
from vmod import *          # noqa: F401,F403
import numpy as np
S = fits(); AS = 2.1e-9
Q_C = 1.9742296             # charge of chi quanta over hbar at C=249 (v6_quanta), taken as given
NAMES = sorted(S)
def hbar(E): return (E/MPL)**4
def gstar(T): return 10.75 if T < .1 else 106.75 if T > 100 else 61.75
def tdec(al, m, E):
    """GeV, from Gamma=H with radiation only"""
    G = al*m*E*E/MPL; T = 1.
    for _ in range(50): T = math.sqrt(G*MPL)*(90/math.pi**2/gstar(T))**.25
    return T
def point_C(m, al, st="pd_dovekie_d1", chi0=.5, C=249., E=2.2e16, P=45., **kw):
    """period P fitted so that phi freezes at the same point of the plateau"""
    for _ in range(20):
        U, I = tune(S[st], Eb=E, chi0=chi0, m=m, al=al, R0=Q_C*hbar(E), P=P, C=C, fitm=False, **kw)
        n = U.cyc(I["phase"], chi0, stopH=1e6*I["H0"])["phi_freeze"]*40/FRZ
        if abs(n-P) < 1e-8: break
        P = n
    return U, I
KW = {"A": dict(chi0=.5, m=7.336e-11), "B": dict(chi0=.6, f=.2, m=2.714e-11)}
def point_AB(lab, al, st="pd_dovekie_d1", E=None, verbose=False):
    """m fitted to the freeze point, E_b to A_s, delta to n_s, all for this alpha (three fits)"""
    kw = dict(KW[lab]); E = E or {"A": 5.777e15, "B": 2.474e15}[lab]; g = []
    for i in range(12):
        U, I = tune(S[st], Eb=E, al=al, **kw); kw["m"] = U.m; o = U.cyc(I["phase"], U.chi0); s = spectrum(U, I, o)
        if not i: d = dN(U, I, names=("radiation",))
        r = math.log(d["N1"]**2*s["P"]/AS); g.append((math.log(E), r))
        if verbose: print(lab, al, E, r, flush=True)
        if abs(r) < 1e-4: break
        sl = 4. if len(g) < 2 else (g[-1][1]-g[-2][1])/(g[-1][0]-g[-2][0]); E = math.exp(g[-1][0]-r/sl)
    return U, I, o, s
def release(U, I, o):
    """state when phi mod P reaches the end of the mass switch-off, or the end of the late branch"""
    L = o["late"]; n = L.t[-1]; p, pi = L.y[:, -1]; a3 = math.exp(3*n); G = U.G(p)[0]; v = pi/a3/G
    return dict(n=n, p=p, v=v, H=U.H(G*v*v/2+U.V(p)[0]+o["R"]*math.exp(-4*n)+o["M"]/a3), full=p % U.P >= U.off[1]-1e-6)
T0_EV = 2.34865e-4; EV = lambda h: 2.1332e-33*h
def T_at(I, n): return T0_EV/EV(I["h"])*I["H0"]*math.exp(I["N0"]-n)     # photon temperature in model units
def k_ell(I, ell=2.): return 1.43e-4*(ell/2)*I["H0"]*math.exp(I["N0"])/(I["h"]/2997.92458)   # comoving, a=1 at the bounce; 1.43e-4/Mpc is l=2
def num(o): return {k: float(v) for k, v in o.items() if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)}
