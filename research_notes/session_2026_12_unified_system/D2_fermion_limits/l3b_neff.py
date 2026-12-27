"""N_eff after reheating with a share f of the decay energy going to neutrinos. One common neutrino temperature (strong mixing), Fermi-Dirac shape, energy exchange rates written from memory (F(T1,T2)=32*0.884(T1^9-T2^9)+56*0.829 T1^4 T2^4 (T1-T2), G_F^2/pi^5); checks: standard value and the pairs of arXiv:2501.01369 (5.96 MeV: 2.98, 3.79 MeV: 2.58). No spectral distortion. A neutrino of GeV energy scatters on e+- and gives most energy to the plasma while E>>T, so the true effective share lies between 0 and f."""
import json, math, os
import numpy as np
from scipy.integrate import solve_ivp
from hnl import GF, S2W, MPL, parts, ML, isq
from chain import GMIN
HERE = os.path.dirname(os.path.abspath(__file__)); ME = .51099895
x = np.linspace(1e-4, 40, 4000)
def em(T):
    e = np.sqrt(x*x+(ME/T)**2); f = 1/(np.exp(np.minimum(e, 700))+1); r = 2/math.pi**2*T**4*np.trapezoid(x*x*e*f, x); p = 2/3/math.pi**2*T**4*np.trapezoid(x**4/e*f, x); return math.pi**2/15*T**4+r, math.pi**2/45*T**4+p
TT = np.geomspace(.005, 400, 900); E = np.array([em(t) for t in TT]); lT = np.log(TT); Rl, Pl = np.log(E[:, 0]), np.log(E[:, 1]); dR = np.gradient(Rl, lT)
G5 = GF**2*1e-12/math.pi**5   # MeV^-4
F = lambda a, b: 32*.884*(a**9-b**9)+56*.829*a**4*b**4*(a-b)
CE = (1+4*S2W+8*S2W**2)+2*(1-4*S2W+8*S2W**2); M = MPL*1e3
def neff(G, f):
    """G in GeV"""
    G = G*1e3; T0 = min(60*math.sqrt(G/72.2/6.58e-22), 300.); H0 = 1.; rn = 21/8*math.pi**2/15*T0**4; re = float(np.exp(np.interp(math.log(T0), lT, Rl)))
    # start on the attractor: rho_X from rho_r=(2/5) Gamma rho_X/H
    H = (rn+re)*5/2/(3*M*M*G); rx = 3*M*M*H*H-rn-re
    def rhs(n, y):
        X = rx*math.exp(-3*n-y[2]); Tg = math.exp(y[0]); r = math.exp(np.interp(y[0], lT, Rl)); p = math.exp(np.interp(y[0], lT, Pl)); nu = y[1]*math.exp(-4*n); Tn = (nu/(21/8*math.pi**2/15))**.25; H = math.sqrt((X+r+nu)/3)/M; q = G5*CE*F(Tg, Tn)
        return [(-3*(r+p)+((1-f)*G*X-q)/H)/(r*np.interp(y[0], lT, dR)), math.exp(4*n)*(q+f*G*X)/H, G/H]
    s = solve_ivp(rhs, (0, 60), [math.log(T0), rn, 0.], method="LSODA", rtol=1e-7, atol=[1e-9, rn*1e-10, 1e-9], events=[(lambda e: (setattr(e, "terminal", True), e)[1])(lambda n, y: y[0]-math.log(.008))]); n = s.t[-1]; return s.y[1, -1]*math.exp(-4*n)/(math.pi**2/15*math.exp(4*s.y[0, -1]))*8/7*(11/4)**(4/3)
def share(MN, fl):
    """share of the rest energy of N that goes to neutrinos: primary neutrinos (3 nu: 1; three-body: 1/3; nu meson: (1-x^2)/2), tau decays 0.4 of the tau energy (from memory, rough), stopped mu 0.7 of its mass, stopped pi+- 1 of 1.32 m_pi: hadronic part taken as 0.12 of hadronic energy (rough)"""
    from hnl import P0, V0
    p = parts(MN, fl); w = sum(p.values()); s = 0; hm = {n[0]: n[1] for n in P0+V0}
    for k, v in p.items():
        if k == "3nu": e = 1.
        elif k.startswith("nu "): h = hm.get(k[3:]); e = (1-(h/MN)**2)/2 if h else 1/3; e += (.12*(1-e) if isq(k) else 2*.4/3 if "tautau" in k else 0.)
        elif isq(k): e = .12*2/3+(.4/3 if fl == "tau" else 0.)
        else: e = 1/3+(.4/3 if fl == "tau" else 0.)+(.4/3 if " tau " in k else 0.)
        s += v*e
    return s/w
if __name__ == "__main__":
    o = dict(gmin=GMIN, check={"T_RH 20 MeV": neff(GMIN*(20/5.96)**2, 0.), "5.96 MeV (paper 2.98)": neff(GMIN, 0.), "3.79 MeV (paper 2.58)": neff(GMIN*(3.79/5.96)**2, 0.)}, share={fl: {str(m): share(m, fl) for m in (.2, .45, .9, 2., 5., 10., 40.)} for fl in ML}); print(o)
    o["rows"] = []
    for g in (1., 1.1, 1.3, 1.5, 2., 3., 5., 10., 30.):
        r = dict(G_over_min=g, T_RH_3H=5.96*math.sqrt(g), **{"f=%.1f" % f: neff(g*GMIN, f) for f in (0., .1, .2, .3, .5, .7, 1.)}); o["rows"].append(r); print({k: round(v, 4) for k, v in r.items()}, flush=True)
    json.dump(o, open(os.path.join(HERE, "l3b_neff.json"), "w"), indent=0, default=float)
