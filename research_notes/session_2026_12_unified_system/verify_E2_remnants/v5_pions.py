"""Own neutron-proton network with charged pions. Weak rates by numerical integration over the electron spectrum (Born), normalised to a lifetime of 879.4 s, with separate neutrino temperature. Pions: stopped pi- + p -> n (1.5 mb c, from the D4 text, order known from memory) and pi+ + n -> p, lifetime 26 ns.
Limit: change of Yp by 0.01 (as in D4) and, after 200 s, 3e-6 extra neutrons per proton."""
import json, math, os, numpy as np
from scipy.integrate import solve_ivp, quad
HERE = os.path.dirname(os.path.abspath(__file__)); Q, me = 1.2933, .511; NG = 6.1e-10
gq = np.linspace(0, 40, 4000)
def rho(T):          # photons and e+- , MeV^4, and pressure
    x = me/T; e = np.sqrt(gq**2+x*x); f = 1/(np.exp(np.minimum(e, 700))+1); return math.pi**2/15*T**4+2/math.pi**2*T**4*np.trapezoid(gq**2*e*f, gq), math.pi**2/45*T**4+2/3/math.pi**2*T**4*np.trapezoid(gq**4/e*f, gq)
s = lambda T: sum(rho(T))/T
a3 = lambda T: s(T)                       # s a^3 constant after decoupling
TT = np.geomspace(20, .008, 500); S = np.array([s(T) for T in TT]); a = (S[0]/S)**(1/3); Tn = TT[0]/a; Tn = np.where(TT > 3, TT, Tn/np.interp(3., TT[::-1], (Tn/TT)[::-1])); H = np.array([math.sqrt((rho(T)[0]+7/8*math.pi**2/15*2*3*n**4/2)/3)/2.435e21 for T, n in zip(TT, Tn)])*1.519e21; la = np.log(a); t = np.concatenate([[0], np.cumsum(np.diff(la)*(1/H[1:]+1/H[:-1])/2)])+1/2/H[0]
I0 = quad(lambda e: e*math.sqrt(max(e*e-me*me, 0))*(Q-e)**2, me, Q)[0]*1.036*1.02; K = 1/879.4/I0          # Coulomb factor from memory, small
E_ = np.concatenate([np.linspace(me+1e-6, 3, 1500), np.linspace(3.002, 60, 3000)])
def lam(T, Tnu):
    p = np.sqrt(E_**2-me**2); f = lambda x, T: 1/(np.exp(np.clip(x/T, -500, 500))+1); w = E_*p; I = lambda y: float(np.trapezoid(y, E_))
    np_ = I(w*(E_+Q)**2*f(E_, T)*(1-f(E_+Q, Tnu)))+I(np.where(E_ > Q, w*(E_-Q)**2*(1-f(E_, T))*f(E_-Q, Tnu), 0))+I(np.where(E_ < Q, w*(Q-E_)**2*(1-f(E_, T))*(1-f(Q-E_, Tnu)), 0))
    pn_ = I(w*(E_+Q)**2*(1-f(E_, T))*f(E_+Q, Tnu))+I(np.where(E_ > Q, w*(E_-Q)**2*f(E_, T)*(1-f(E_-Q, Tnu)), 0))+I(np.where(E_ < Q, w*(Q-E_)**2*f(E_, T)*f(Q-E_, Tnu), 0)); return K*np_, K*pn_
R = np.array([lam(T, n) for T, n in zip(TT, Tn)]); lt = np.log(t); fT = lambda z: math.exp(np.interp(z, lt, np.log(TT))); a_, b_ = (lambda z: np.exp(np.interp(z, lt, np.log(R[:, 0])))), (lambda z: np.exp(np.interp(z, lt, np.log(np.maximum(R[:, 1], 1e-300)))))
tD = 200.
def go(t0, x0): r = solve_ivp(lambda z, x: [(-a_(z)*x[0]+b_(z)*(1-x[0]))*math.exp(z)], (math.log(t0), math.log(tD)), [x0], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True); return r
t0 = float(t[np.argmax(TT < 8)]); B = go(t0, 1/(1+math.exp(Q/8))); X = lambda q: float(B.sol(math.log(q))[0]); Y0 = X(tD); print("t(1 MeV)", np.interp(1, TT[::-1], t[::-1]), "t(0.1 MeV)", np.interp(.1, TT[::-1], t[::-1]), "Yp =", 2*Y0)
tp = np.geomspace(.1, 3e4, 40); out = []
for q in tp:
    T = fT(math.log(q)); nb = NG*2*1.20206/math.pi**2*(T/1.97327e-11)**3; P = 2.6033e-8*nb*4.5e-17
    if q < tD: x = X(q); d = P*.5*(1-2*x)*1e-3; n = .01/abs(2*(go(q, x+d).y[0, -1]-Y0)/1e-3)
    else: n = 3e-6/(.5*P)
    out.append(n*8.7e-11)
json.dump(dict(t=list(map(float, tp)), limit_per_entropy=out, Yp=2*Y0), open(os.path.join(HERE, "v5_pions.json"), "w"), indent=0); D = json.load(open(os.path.join(HERE, "..", "D4_joint_derived", "g1_clumps.json")))["pion_limit_full"]; print([("%.2g" % q, "own/D4 %.2f" % (n/8.7e-11/np.exp(np.interp(math.log(q), np.log(D["t"]), np.log(D["n"]))))) for q, n in zip(tp, out)][::3])
