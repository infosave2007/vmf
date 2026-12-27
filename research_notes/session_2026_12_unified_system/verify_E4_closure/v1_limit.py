"""V1. Own limit on energy released by matter-like remnants at 0.03-30 s, for the split of the energy that weakens it most.
Variables against N=ln a: ln T (plasma), ln T_nue, ln T_numu,tau, neutron share, hard neutrino energy, time. Energy exchange: arXiv:2001.04466 eq. (3.4)-(3.6) (coefficients 0.884, 0.829 found in the text).
Weak rates: Born integrals over the electron energy, normalised to 878.4 s. Hard neutrinos of 30 MeV: cross-section 9.5e-44 E^2 cm^2 and loss 0.40 G_F^2 T^4 E (both from memory).
Limit: N_eff 2.4-3.6 and Yp 0.235-0.255, as declared by the builder. Ratio r = remnant energy / radiation energy at t=tau if nothing had decayed (T=0.859/sqrt(tau) MeV)."""
import json, math, os, sys, numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); ME, HBAR, MPL, GF, QN = .51099895, 6.582119569e-22, 2.435323e21, 1.1663788e-11, 1.29333
_u = (np.arange(3000)+.5)/3000*45.
def plasma(T): x = ME/T; e = np.sqrt(_u*_u+x*x); f = 1/(np.exp(e)+1); d = _u[1]-_u[0]; return math.pi**2/15*T**4+2/math.pi**2*T**4*np.sum(_u**2*e*f)*d, math.pi**2/45*T**4+2/3/math.pi**2*T**4*np.sum(_u**4/e*f)*d
_T = np.geomspace(.004, 60, 700); _P = np.array([plasma(t) for t in _T]); _l = np.log(_T); _lr, _lp = np.log(_P[:, 0]), np.log(_P[:, 1]); _dl = np.gradient(_lr, _l)
rho = lambda lT: math.exp(np.interp(lT, _l, _lr)); prs = lambda lT: math.exp(np.interp(lT, _l, _lp)); dlr = lambda lT: float(np.interp(lT, _l, _dl))
C1 = 7*math.pi**2/120                                    # one flavour with anti-neutrinos
FF = lambda a, b: 32*.884*(a**9-b**9)+56*.829*a**4*b**4*(a-b)
KE, KM = .727**2+.233**2, .273**2+.233**2; CX = GF**2/math.pi**5/HBAR
def weak(T, Tn):
    E = ME+1e-9+(np.arange(4000)+.5)/4000*(32*max(T, Tn)+4); d = E[1]-E[0]; p = np.sqrt(E*E-ME*ME); o = lambda x: 1/(np.exp(np.clip(x, -500, 500))+1); w = p*E*d
    a = np.sum(w*(E+QN)**2*o(E/T)*o(-(E+QN)/Tn)); b = np.sum(w*(E-QN)**2*o(-E/T)*o((E-QN)/Tn)); A = np.sum(w*(E+QN)**2*o(-E/T)*o((E+QN)/Tn)); B = np.sum(w*(E-QN)**2*o(E/T)*o(-(E-QN)/Tn)); return a+b, A+B
# b covers nu capture (E>Q) and decay (E<Q): occupation of the neutrino of energy E-Q, negative energy = 1 - occupation of the anti-neutrino
_e = ME+(np.arange(20000)+.5)/20000*(QN-ME); I0 = np.sum(np.sqrt(_e**2-ME**2)*_e*(QN-_e)**2)*(_e[1]-_e[0])
_a, _b = np.linspace(math.log(.03), math.log(40), 80), np.linspace(-.8, .8, 21); _R = np.log(np.array([[weak(math.exp(x), math.exp(x+y)) for y in _b] for x in _a])/I0/878.4+1e-300)
def rates(lT, lTn):
    x = min(max((lT-_a[0])/(_a[1]-_a[0]), 0), 78.999); y = min(max((lTn-lT-_b[0])/(_b[1]-_b[0]), 0), 19.999); i, j = int(x), int(y); x -= i; y -= j; return np.exp((1-x)*((1-y)*_R[i, j]+y*_R[i, j+1])+x*((1-y)*_R[i+1, j]+y*_R[i+1, j+1]))
EH, SG, KL = 30., 9.5e-44*2.99792e10/(1.97327e-11)**3, .40
def solve(r, tau, fem, hard=True, Ti=15., Tf=.02, rh_direct=None):
    """r as in the header, or rh_direct = remnant/radiation at Ti for a real matter era"""
    s = lambda T: (rho(math.log(T))+prs(math.log(T)))/T+4/3*3*C1*T**3; T1 = .859/math.sqrt(tau); w = rh_direct*(rho(math.log(Ti))+3*C1*Ti**4) if rh_direct else r*(rho(math.log(T1))+3*C1*T1**4)*s(Ti)/s(T1); t0 = MPL*HBAR/2*math.sqrt(3/(rho(math.log(Ti))+3*C1*Ti**4+w))
    def f(N, y):
        lT, l1, l2, X, h, t = y; T, a, b = math.exp(lT), math.exp(l1), math.exp(l2); rm = w*math.exp(-3*N-(t-t0)/tau); rh = max(h, 0)*math.exp(-4*N); rg = rho(lT); r1, r2 = C1*a**4, 2*C1*b**4; H = math.sqrt((rg+r1+r2+rm+rh)/3)/MPL/HBAR
        q1 = CX*(4*KE*FF(T, a)+2*FF(b, a)); q2 = CX*(8*KM*FF(T, b)-2*FF(b, a)); src = rm/tau; k = KL*GF**2*T**4*EH/HBAR; soft = k*rh if hard else (1-fem)*src; lam = rates(lT, l1); c = .2*rh/EH/2*EH**2*SG if hard else 0.
        return [(-3*H*(rg+prs(lT))-q1-q2+fem*src)/(rg*dlr(lT))/H, (-4*H+(q1+soft/3)/r1)/4/H, (-4*H+(q2+2*soft/3)/r2)/4/H, (-(lam[0]+c)*X+(lam[1]+c)*(1-X))/H, ((1-fem)*src-soft)*math.exp(4*N)/H if hard else 0., 1/H]
    end = lambda N, y: y[0]-math.log(Tf); end.terminal = True; mid = lambda N, y: y[0]-math.log(.0745); L = math.log(Ti); q = solve_ivp(f, (0, 40), [L, L, L, 1/(1+math.exp(QN/Ti)), 0., t0], method="LSODA", rtol=1e-6, atol=[1e-8]*4+[1e-6*w+1e-30, 1e-8], events=[end, mid]); y = q.y[:, -1]; Tg = math.exp(y[0])
    return (C1*math.exp(4*y[1])+2*C1*math.exp(4*y[2])+max(y[4], 0)*math.exp(-4*q.t[-1]))/C1/((4/11)**(4/3)*Tg**4), 2*float(q.y_events[1][-1][3])
def limit(a):
    tau, fem, c = a; ok = lambda r: (lambda z: 2.4 < z[0] < 3.6 and .235 < z[1]*c < .255)(solve(r, tau, fem)); lo, k = 0., 3e-3
    while k < 100 and ok(k): lo = k; k *= 2
    if k >= 100: return 100.
    hi = k; lo = lo or 1e-3
    for _ in range(6): z = math.sqrt(lo*hi); lo, hi = (z, hi) if ok(z) else (lo, z)
    return lo
if __name__ == "__main__":
    import multiprocessing as mp
    n0, y0 = solve(1e-9, .1, .5); c = .247/y0; o = dict(standard=[n0, y0]); print("standard", n0, y0); o["check_2501.01369"] = []
    for T, pub in ((5, 2.889), (6, 2.980), (7, 3.017), (10, 3.042)):
        for d in (1, 3): G = d*math.sqrt(math.pi**2/90*10.75)*T**2/MPL/HBAR; z = solve(0, 1/G, 1., hard=False, Ti=40., rh_direct=100.); o["check_2501.01369"].append(dict(T_RH=T, published=pub, Gamma_over_H=d, own=z[0])); print(o["check_2501.01369"][-1], flush=True)
    F = [round(x, 3) for x in np.arange(.5, .901, .025)]; TA = (.1, .13, .16, .2, .3, .5, 1., 3., 10., 30.); J = [(t, f, c) for t in TA for f in F]
    with mp.get_context("fork").Pool(2) as p: L = p.map(limit, J, chunksize=1)
    o["rows"] = []
    for t in TA: d = {j[1]: l for j, l in zip(J, L) if j[0] == t}; b = max(d, key=d.get); o["rows"].append(dict(tau_s=t, weakest=d[b], split=b, all=d)); print(t, "%.3g at %.3f" % (d[b], b), {k: float("%.2g" % v) for k, v in d.items()}, flush=True)
    json.dump(o, open(os.path.join(HERE, "v1_limit.json"), "w"), indent=0)
