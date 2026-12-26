"""Own joint solution of variant C on the background solver of the earlier check (vbg.py): P by secant on the freeze point, B and V_DE by vbg.tune, C and delta by the own mode solver."""
import json, math, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "verify_H2_one_action_cycle")]
import numpy as np
import vbg
from vbg import Uni, fits, tune, FRZ, MPL, PIV
from bq import Track, modes, charge, KS
FITS = fits(); EB = 2.2e16; HB = (EB/MPL)**4; Q1 = .01545; TRK = {}
def track(P):
    k = round(P, 6)
    if k not in TRK: TRK.clear(); TRK[k] = Track(P)
    return TRK[k]
def Pchi(P, k, dl):
    """k^3 |chi_k|^2 / 2 pi^2 at the bounce for C=1 with the smooth main F; divided by C for F times C"""
    T = track(P); lf = T.lnF(C=1., dl=dl); return np.array([HB*q**3/2/math.pi**2*modes(T, lf, [q], 100., stop=T.phase)[0] for q in np.atleast_1d(k)])
def spec(P, kp, As=2.1e-9, ns=.965):
    f = lambda d: (lambda p: (1+math.log(p[2]/p[0])/2, p[1]))(Pchi(P, kp*np.exp([-1., 0., 1.]), d)); a, b = .009, .011; fa, fb = f(a)[0]-ns, f(b)[0]-ns
    for _ in range(12):
        c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; r = f(c); fb = r[0]-ns
        if abs(fb) < 1e-7: break
    return b, r[1]
def qtab():
    t = [r for r in json.load(open(os.path.join(HERE, "v1_quanta.json"))) if r[0] == "main" and r[2] == 48.5]; t.sort(key=lambda r: r[1]); return lambda C: float(np.exp(np.interp(math.log(C), np.log([r[1] for r in t]), np.log([r[6] for r in t]))))
def tdec(m, al, E=EB):
    G = al*m*E*E/MPL; T = 1.
    for _ in range(30): g = 106.75 if T > 100 else 61.75 if T > .2 else 10.75; T = math.sqrt(G*MPL)*(math.pi**2*g/90)**-.25
    return T
def background(st, m, al, R0, P=49., chi0=.5, C=190., tol=1e-7, phase=1.30912, **kw):
    """P from phi_freeze=FRZ P/40"""
    def g(P):
        U, I = tune(st, Eb=EB, chi0=chi0, m=m, al=al, R0=R0, P=P, C=C, fitm=False, phase=phase, **kw); return U, I, U.cyc(phase, chi0, stopH=1e5*I["H0"])["phi_freeze"]-FRZ*P/40
    a = P; _, _, fa = g(a); b = a+fa; h = []
    for _ in range(20):
        U, I, fb = g(b); h.append((b, fb))
        if abs(fb) < tol: return b, U, I, (fb-fa)/(b-a)
        c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c
    raise RuntimeError("P")
def dn(U, I, e=.01):
    """central difference in chi_0: N1 at fixed H in the radiation era (z about 1e9), shift of the freeze point, S and f_NL"""
    H = math.sqrt(I["x0"]*I["orr"]*(1e9)**4/3); c = U.chi0; r = [U.cyc(I["phase"], c*(1+s*e), stopH=H) for s in (-1, 0, 1)]; N = [q["N"] for q in r]; h = c*e
    N1 = (N[2]-N[0])/2/h; N2 = (N[2]-2*N[1]+N[0])/h/h; S = (math.log(r[2]["M"]/r[0]["M"])-.75*math.log(r[2]["R"]/r[0]["R"]))/2/h/N1
    return dict(N1=N1, fNL=5/6*N2/N1**2, S=S, r_shift=-(r[2]["phi_freeze"]-r[0]["phi_freeze"])/2/h/N1/2/math.sqrt(6))
def joint(fit, m, al, qf, C=190., P=49., chi0=.5, qscale=1.):
    st = FITS[fit]
    for it in range(8):
        R0 = (qscale*qf(C)+2*Q1)*HB; P, U, I, sl = background(st, m, al, R0, P, chi0, C)
        if it == 0: d = dn(U, I)
        kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); dl, p = spec(P, kp); C2 = d["N1"]**2*p/2.1e-9; done = abs(C2/C-1) < 1e-5; C = C2
        if done: break
    d = dn(U, I); o = U.cyc(I["phase"], chi0); T = tdec(m, al)
    r = dict(fit=fit, m=m, alpha=al, P=P, C=C, delta=dl, R0_over_hbar=R0/HB, N0=I["N0"], T_dec_GeV=T, m_GeV=m*EB**2/MPL, dmismatch_dP=sl, **d)
    if not o.get("trap"): r.update(N_cycle=o["n_end"], phase=o["phi_end"], k_over_T=2*I["H0"]*0+1.43e-4*6.3950e-30/2.348e-4*math.exp(o["n_end"]))
    else: r["trap"] = True
    return U, I, r
def chain(U, I, n=5):
    p, c, R, M, rows = I["phase"]-.1, U.chi0, 0., 0., []
    for _ in range(n):
        o = U.cyc(p, c, R, M)
        if o.get("trap"): return rows+["trap"]
        rows.append([o["phi_end"], o["phi_freeze"], o["n_end"]]); p, c, R, M = o["phi_end"], U.Aend, o["R_end"], o["M_end"]
    return rows
