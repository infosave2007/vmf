"""Units, g*(T), background of variant C, traces of chi amplitude and temperature. Scratch files only through C3_WORK."""
import os, sys, math, json
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.environ.get("C3_WORK", "")
sys.path.insert(0, os.path.join(HERE, "..", "verify_H2_one_action_cycle"))
from vmod import *
EB = 2.2e16; HB = (EB/MPL)**4; UNIT = EB**2/MPL                  # GeV per unit of mass
R0C = 1.9742296*HB; CC = 249.; ST = fits()["pd_dovekie_d1"]
SEC = 6.582e-25                                                   # GeV in 1/s
_T = np.array([1e-5, 1e-4, 5e-4, 2e-3, 1e-2, .05, .1, .15, .2, .5, 1., 5., 20., 50., 100., 200., 1e30])
_G = np.array([3.36, 3.4, 7., 10.6, 10.76, 14.4, 17.3, 27., 45., 61.8, 74., 86., 88., 96., 101., 106.75, 106.75])  # entropy-like table, from memory, 10 percent
def gs(T): return float(np.interp(math.log(T), np.log(_T), _G))
def T_of_rate(G):
    """T with H_rad(T)=G"""
    T = 1.
    for _ in range(60): T = (G*MPL)**.5*(90/math.pi**2/gs(T))**.25
    return T
def rate_of_T(T): return math.sqrt(math.pi**2*gs(T)/90)*T*T/MPL
def T_of_rho(r):
    T = r**.25
    for _ in range(40): T = (30*r/math.pi**2/gs(T))**.25
    return T
G_LIT = (5.96/.7)**2*SEC          # T_RH>5.96 MeV of 2501.01369 with their eq. (3) T_RH=0.7 MeV (Gamma s)^(1/2), that is Gamma=3H
G_BBN = (3.67/.7)**2*SEC          # BBN only, same paper
G_BRIEF = rate_of_T(5e-3)         # rule of BRIEF_C with Gamma=H
def tuneC(m, al, chi0=.5, R0=R0C, P=44., st=ST, cls=None, **kw):
    """period P fitted to the freeze point (a fit)"""
    for _ in range(25):
        U, I = tune(st, chi0=chi0, m=m, al=al, R0=R0, P=P, C=CC, fitm=False, **kw)
        n = U.cyc(I["phase"], chi0, stopH=1e6*I["H0"])["phi_freeze"]*40/FRZ
        if abs(n-P) < 1e-9: break
        P = n
    return U, I
def trace(U, I, npt=6000):
    """columns n, H, T_SM, chi, rho_chi, rho_quanta, phi, F chidot^2 rate (GeV units, chi is the amplitude in the fluid part); T_SM from its own quadrature of the decay source"""
    o = U.cyc(I["phase"], U.chi0, trace=True); f, g = o["field"], o["fluid"]; X = o["X0"]; rows = []; src = []; g0 = U.al*U.m
    for n in np.linspace(f.t[0]+1e-6, f.t[-1], npt):
        y = f.sol(n); a3 = math.exp(3*n); v = y[1]/a3; F = math.exp(U.lnF(y[0])[0]); w = y[3]/a3/F; m = U.mass(y[0])[0]; W = F*m*m*U.u(y[2])[0]
        Rq = U.R0*math.exp(-4*n); rho = v*v/2+F*w*w/2+U.V(y[0])[0]+W+y[4]*math.exp(-4*n)+y[5]/a3; H = U.H(rho)
        src.append(U.al*m*F*w*w*math.exp(4*n)/H); rows.append([n, H*UNIT, 0., y[2]*MPL, (F*w*w/2+W)*EB**4, Rq*EB**4, y[0]])
    for n in np.linspace(g.t[0]+1e-6, g.t[-1], npt//3):
        z = g.sol(n); r = X*math.exp(-z[4]-3*n); rho = (z[1]*math.exp(-3*n))**2/2+U.V(z[0])[0]+r+z[2]*math.exp(-4*n)+z[3]*math.exp(-3*n); H = U.H(rho)
        src.append(g0*r*math.exp(4*n)/H); rows.append([n, H*UNIT, 0., math.sqrt(2*r)/U.m*MPL, r*EB**4, U.R0*math.exp(-4*n)*EB**4, z[0]])
    t = np.array(rows); s = np.array(src); R = np.concatenate([[0.], np.cumsum((s[1:]+s[:-1])/2*np.diff(t[:, 0]))])
    for i in range(len(t)): t[i, 2] = T_of_rho(max(R[i]*math.exp(-4*t[i, 0])*EB**4, 1e-40))
    return o, t
def save(name, d): json.dump(d, open(os.path.join(HERE, name), "w"), indent=1, default=float)
