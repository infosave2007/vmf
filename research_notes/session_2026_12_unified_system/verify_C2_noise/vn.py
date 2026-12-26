"""Own pieces of the check. Background to the release of chi from vbg (project verifier code) or h2core; everything after the release,
the quench, the bath and the integrals are written here again.

Release to next bounce: clock phi, unknown (ln v, H, N) with H from Hdot, not from the density law.
Modes: chi=(M1 u+M2 p)/sqrt(F) with u,p canonical at the release (a=1 there).
"""
import sys, os, json, math
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "verify_H2_one_action_cycle"))
import vbg
from vmod import dN, fits, tune, FRZ, MPL
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.special import gamma as Gf
S = fits(); AS = 2.1e-9; QC = 1.9742296; E0 = 2.2e16
KB = 8.617333262e-5*2.7255; EVMPC = 1/1.563738e38*1e9          # eV; eV per (1/Mpc)
def solve_C(m, al, st="pd_dovekie_d1", C=249., **kw):
    """secant on P (vbg.tune does the other fits)"""
    f = lambda P: (lambda U, I: (U.cyc(I["phase"], .5, stopH=1e6*I["H0"])["phi_freeze"]*40/FRZ-P, U, I))(*tune(S[st], Eb=E0, chi0=.5, m=m, al=al, R0=QC*(E0/MPL)**4, P=P, C=C, fitm=False, **kw))
    a, b = 43.0, 43.5; fa, fb = f(a), f(b)
    for _ in range(12):
        c = b-fb[0]*(b-a)/(fb[0]-fa[0]); a, fa, b = b, fb, c; fb = f(b)
        if abs(fb[0]) < 1e-8: break
    return fb[1], fb[2]
def release(U, I):
    o = U.cyc(I["phase"], U.chi0); n = o["late"].t[-1]; p, pi = o["late"].y[:, -1]
    assert abs(p-U.off[1]) < 1e-6, "window not finished"
    return dict(n=n, p=p, v=pi*math.exp(-3*n), R=o["R"], M=o["M"], nb_vbg=o["n_end"], phi_end=o["phi_end"], phi_turn=o.get("phi_turn"))
class After:
    """own integration from the release to the bounce and the modes on it"""
    def __init__(s, U, I, rel, dl):
        s.U, s.I, s.rel, s.dl = U, I, rel, dl; s.H0 = I["H0"]; n, p, v, R, M = (rel[k] for k in "npvRM"); s.n = n
        rho = v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M*math.exp(-3*n); s.H1 = U.H(rho); s.v = v
        s.R, s.M = R, M
        def rhs(ph, y):
            v = math.exp(y[0]); H = y[1]*s.H0; V, Vp = U.V(ph); ent = v*v+4/3*R*math.exp(-4*y[2])+M*math.exp(-3*y[2]); q = 12*H*H; x = q/2/(1+math.sqrt(max(1-q, 0.)))
            d = 1+2*U.d0*(math.exp(-x/U.xs) if x < 700*U.xs else 0.); return [(-3*H*v-Vp)/v/v, -.5*ent*(1-2*x)/d/v/s.H0, H/v]
        e = lambda ph, y: 12*(y[1]*s.H0)**2-.04; e.terminal = True
        s.sol = solve_ivp(rhs, (p, p+60), [math.log(v), s.H1/s.H0, n], method="DOP853", rtol=1e-10, atol=[1e-11, 1e-12, 1e-11], events=e, max_step=.05, dense_output=True); s.pe = s.sol.t[-1]
        i = int(np.argmin(abs(s.sol.y[1]))); s.phi_turn = s.sol.t[i]; q = s.sol.y[:, -1]; H = q[1]*s.H0
        V = U.V(s.pe)[0]; x = (1-math.sqrt(1-12*H*H))/2; s.law = (math.exp(2*q[0])/2+V)/x-1       # own check of the density law at the end
        # last piece: density of order one, density law with the sign of cos q, q from -acos(sqrt x) to 0
        f = lambda t, y: [y[1], -math.sqrt(3)*math.sin(y[2])*math.cos(y[2])*y[1]-U.V(y[0])[1], math.sqrt(3)/2*y[1]**2, math.sin(y[2])*math.cos(y[2])/math.sqrt(3)]
        g = lambda t, y: y[2]; g.terminal = True
        r = solve_ivp(f, (0, 200), [s.pe, math.exp(q[0]), -math.acos(math.sqrt(x)), q[2]], method="DOP853", rtol=1e-10, atol=1e-12, events=g, max_step=.05); s.nb = r.y[3, -1]; s.phi_bounce = r.y[0, -1] % U.P
        s.l0 = U.lnF(p, dl)[0]; s.T = KB/(vbg.X0 and (I["h"]/2997.92458*EVMPC))*s.H0*math.exp(I["N0"]-n)          # photon T/H0 today times redshift
        s.k2 = lambda l=2.: l/14000./(I["h"]/2997.92458)*s.H0*math.exp(I["N0"]+s.nb-n)                              # k=l/(14 Gpc)=1.4286e-4 l/2
    def tr(s, k):
        """(M1,M2): chi sqrt(F_rel) at the bounce for u=1,p=0 and u=0,p=1"""
        U = s.U; sc = max(k, s.H0)
        def f(ph, Y):
            lv, h, n = s.sol.sol(ph); v = math.exp(lv); e = n-s.n; F = math.exp(U.lnF(ph, s.dl)[0]-s.l0); a = sc*math.exp(-3*e)/F/v; b = -k*k/sc*math.exp(e)*F/v
            return [a*Y[1], b*Y[0], a*Y[3], b*Y[2]]
        r = solve_ivp(f, (s.rel["p"], s.pe), [1., 0., 0., 1.], method="LSODA", rtol=1e-8, atol=1e-12); y = r.y[:, -1]; return y[0], y[2]/sc
    def massless(s, k, dep=300.):
        """standard vacuum spectrum, start inside the horizon in the contraction; k physical at the release"""
        U = s.U; ps = np.linspace(s.phi_turn, s.pe, 3000)
        def z(ph): lv, h, n = s.sol.sol(ph); v = math.exp(lv); l, lp = U.lnF(ph, s.dl); return v, n-s.n, l-s.l0, h*s.H0+lp*v/2, h*s.H0
        p0 = next((q for q in ps if k*math.exp(-z(q)[1]) < dep*max(abs(z(q)[3]), abs(z(q)[4]))), None); v, n0, L0, g, _ = z(p0); kk = k*math.exp(-n0)
        def f(ph, Y): v, n, L, _, _ = z(ph); F = math.exp(L-L0); e = math.exp(n-n0); a = kk/e**3/F/v; b = -kk*e*F/v; return [a*Y[2], a*Y[3], b*Y[0], b*Y[1]]
        y = solve_ivp(f, (p0, s.pe), [1., 0., -g/kk, -1.], method="DOP853", rtol=1e-8, atol=1e-11).y[:, -1]
        return s.hb*k**3/2/math.pi**2*(y[0]**2+y[1]**2)/(2*k*math.exp(2*n0+L0+s.l0))
    @property
    def hb(s): return (s.I["Eb"]/MPL)**4
    def pivot(s): return .05/(s.I["h"]/2997.92458)*s.H0*math.exp(s.I["N0"]+s.nb-s.n)
def tilt(U, I, rel):
    """delta of the tilt from n_s=0.965 on own massless spectrum"""
    def g(d): a = After(U, I, rel, d); k = a.pivot(); return 1+math.log(a.massless(k*math.e)/a.massless(k/math.e))/2-.965
    d = brentq(g, 0., .03, xtol=1e-5); return d, g(0.)+.965
# --- shape near the end of the window: m=m0 c0 z^p
LAW = {"quintic": (10., 3), "septic": (35., 4), "cubic": (3., 2)}
def bessel0(p):
    """u''+s^(2p)u=0, positive-frequency state at large s: <u^2>,<v^2>,<uv> at s=0 (time runs to smaller s, v=-du/ds). Exact, from the Hankel function"""
    nu = 1/(2*p+2); A = math.pi/(4*(p+1))     # u=sqrt(A s) H_nu(s^(p+1)/(p+1)), |u|^2 -> 1/(2 s^p)
    lo = (1/(2*(p+1)))**(-nu)*Gf(nu)/math.pi; hi = (1/(2*(p+1)))**nu/Gf(1+nu); sn = math.sin(math.pi*nu)
    # H=J+iY, Y=(J cos-J_-)/sin;  J~hi s^(1/2), J_- ~ low s^(-1/2)
    lom = (1/(2*(p+1)))**(-nu)/Gf(1-nu); return A*(lom/sn)**2, A*hi**2*(1+(math.cos(math.pi*nu)/sn)**2), None
def quench_num(p, kap, s0=None):
    """same with k: u''+(s^(2p)+kap^2)u=0, own Runge-Kutta run; returns <u^2>,<v^2>,<uv>"""
    s0 = s0 or max((400.)**(1/(p+1)), 0); w = lambda s: math.sqrt(s**(2*p)+kap*kap); w0 = w(s0); dw = p*s0**(2*p-1)/w0     # dw/ds
    f = lambda t, y: [y[2], y[3], -w(s0-t)**2*y[0], -w(s0-t)**2*y[1]]
    y = solve_ivp(f, (0, s0), [1/math.sqrt(2*w0), 0, dw/2/w0/math.sqrt(2*w0), -math.sqrt(w0/2)], method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]
    return y[0]**2+y[1]**2, y[2]**2+y[3]**2, y[0]*y[2]+y[1]*y[3]
def occ(k, m0, W, T, al, law="m", kind="quintic"):
    """occupation at the end of the window: integral over ln z with own Simpson rule; all quantities in H0"""
    x = np.linspace(math.log(1e-16) if kind != "smooth" else math.log(2e-3), 0, 8001); z = np.exp(x)
    if kind == "smooth": Sz = np.exp(-np.logaddexp(0, 1/z-1/np.maximum(1-z, 1e-9)))
    else: Sz = {"quintic": z**3*(10-15*z+6*z*z), "septic": z**4*(35-84*z+70*z*z-20*z**3), "cubic": z*z*(3-2*z)}[kind]
    m = m0*Sz; g = {"m": al*m, "m3": al*m*Sz**2, "fermi": al*m*np.tanh(np.minimum(m/4/T, 50)), "dil": al*m*m/np.hypot(m, k)}[law]*W*z
    from scipy.integrate import cumulative_simpson
    J = np.maximum.accumulate(np.maximum(cumulative_simpson(g, x=x, initial=0.), 0)); q = np.minimum(np.hypot(m, k)/T, 700.); f = g*np.exp(-np.minimum(J, 700))/np.expm1(q)
    return float(np.sum((f[1:]+f[:-1])/2*np.diff(x)))
