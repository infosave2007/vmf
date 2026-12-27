"""Limit on late energy of matter-like remnants for ANY split of the energy between plasma and neutrinos. Three fluids (plasma, nu_e, nu_mu+tau) with the energy exchange of arXiv:2001.04466 eqs. (3.4)-(3.6), remnants with exponential life tau, Born neutron-proton rates scaled to the neutron life, helium = 2 X_n at T=0.0745 MeV (scaled so that the standard case gives 0.247).
Hard neutrinos: every N of this model (0.5 GeV and more, decays only through mixing) puts at least 0.1 of its energy into neutrinos of 30 MeV or more. They turn neutrons and protons into each other, cross-section 8e-44 cm^2 (E/MeV)^2 (from memory), and lose energy at 0.40 G_F^2 T^4 E (total rate 1.27 G_F^2 T^5 at 3.15 T, from memory, all of it counted as loss). E=30 MeV, only 0.2 of them electron neutrinos: all three choices weaken the limit. With hard=0 the neutrinos are thermal at once.
Output: largest mY0 (GeV per entropy, before the release) with N_eff in 2.4-3.6 and Yp in 0.235-0.255 for the weakest split. Units MeV, s."""
import json, math, os, numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
OUT = os.path.dirname(os.path.abspath(__file__)); me, HB, MPm, GF = .51099895, 6.582119569e-22, 2.435323e21, 1.1663788e-11; Q = 1.29333; TN = 878.4; ETA = 6.1e-10
TT = np.geomspace(.005, 40, 500)
def ep(T): z = lambda p: math.sqrt(p*p+me*me); f = lambda p: 1/(math.exp(min(z(p)/T, 600))+1); a = quad(lambda p: p*p*z(p)*f(p), 0, 40*T+5*me, limit=200)[0]*2/math.pi**2; b = quad(lambda p: p**4/3/z(p)*f(p), 0, 40*T+5*me, limit=200)[0]*2/math.pi**2; return math.pi**2/15*T**4+a, math.pi**2/45*T**4+b
EP = np.array([ep(T) for T in TT]); lr, lp = np.log(EP[:, 0]), np.log(EP[:, 1]); lT = np.log(TT); T_of = lambda r: math.exp(np.interp(math.log(r), lr, lT)); p_of = lambda T: math.exp(np.interp(math.log(T), lT, lp)); r_of = lambda T: math.exp(np.interp(math.log(T), lT, lr))
CN = 7/4*math.pi**2/30                                    # one flavour, nu and anti-nu
gE, gM = .727**2+.233**2, .273**2+.233**2; F = lambda a, b: 32*.884*(a**9-b**9)+56*.829*a**4*b**4*(a-b); ER = GF**2/math.pi**5/HB
def wr(T, Tn):
    """n->p and p->n, relative to the free decay integral"""
    fd = lambda x: 1/(math.exp(min(x, 600))+1) if x > -600 else 1.
    def integ(f): x = (np.arange(1500)+.5)/1500*(30*max(T, Tn)+3); return np.sum(f(x))*(x[1]-x[0])
    fv = lambda x: 1/(np.exp(np.clip(x, -600, 600))+1); E = lambda p: np.sqrt(p*p+me*me)
    # integrate over electron momentum
    def np_(p): e = E(p); a = p*p*(Q+e)**2*fv(e/T)*(1-fv((Q+e)/Tn)); k = e-Q; b = p*p*k*k*(1-fv(e/T))*np.where(k > 0, fv(k/Tn), 1-fv(-k/Tn)); return a+b          # n e+ -> p nubar ; n nu -> p e and decay
    def pn_(p): e = E(p); a = p*p*(Q+e)**2*(1-fv(e/T))*fv((Q+e)/Tn); k = e-Q; b = p*p*k*k*fv(e/T)*np.where(k > 0, 1-fv(k/Tn), fv(-k/Tn)); return a+b
    return integ(np_), integ(pn_)
_x = (np.arange(4000)+.5)/4000*math.sqrt(Q*Q-me*me); I0 = np.sum(_x**2*(Q-np.sqrt(_x**2+me*me))**2)*(_x[1]-_x[0])
_LT = np.linspace(math.log(.05), math.log(25), 60); _RR = np.linspace(-.7, .7, 15); _W = np.log(np.array([[wr(math.exp(a), math.exp(a+b)) for b in _RR] for a in _LT])/I0/TN+1e-300)
from scipy.interpolate import RegularGridInterpolator
WI = RegularGridInterpolator((_LT, _RR), _W, bounds_error=False, fill_value=None)
S0 = lambda T: 2*math.pi**2/45*10.75*T**3
EH, SC, CL = 30., 8e-44*2.998e10/7.684e-33, .40
def run(mY, tau, fem, T0=15., Tend=.02, corr=1., hard=1):
    """mY in MeV; fem = share of the decay energy in the plasma. tau in s. returns N_eff, Yp"""
    tb = 0.; r0 = [math.log(r_of(T0)), math.log(CN*T0**4), math.log(2*CN*T0**4), 0., 1/(1+math.exp(Q/T0)), 0.]; rm0 = mY*S0(T0); t0 = math.sqrt(3)*MPm*HB/2/math.sqrt(10.75*math.pi**2/30)/T0**2
    def f(t, y):
        rg, r1, r2 = np.exp(y[:3]); T = T_of(rg); a, b = (r1/CN)**.25, (r2/2/CN)**.25; rm = rm0*math.exp(-3*y[3]-(t-t0)/tau); rh = max(y[5], 0.)*math.exp(-4*y[3]); H = math.sqrt((rg+r1+r2+rm+rh)/3)/MPm/HB; kl = CL*GF**2*T**4*EH/HB; q1 = ER*(4*gE*F(T, a)+2*F(b, a)); q2 = 2*ER*(4*gM*F(T, b)-F(b, a)); s = rm/tau; w = np.exp(WI((min(max(math.log(T), _LT[0]), _LT[-1]), min(max(math.log(a/T), -.7), .7)))); X = y[4]; sn = kl*rh if hard else (1-fem)*s; ch = .2/2*rh*EH*SC if hard else 0.
        return [(-3*H*(rg+p_of(T))-q1-q2+fem*s)/rg, -4*H+(q1+sn/3)/r1, -4*H+(q2+sn*2/3)/r2, H, -(w[0]+ch)*X+(w[1]+ch)*(1-X), ((1-fem)*s-sn)*math.exp(4*y[3])]
    e = lambda t, y: math.exp(y[0])-r_of(Tend)
    e.terminal = True; h = lambda t, y: math.exp(y[0])-r_of(.0745); s = solve_ivp(f, (t0, 1e7), r0, method="LSODA", rtol=1e-6, atol=1e-8, events=[e, h]); y = s.y[:, -1]; Tg = T_of(math.exp(y[0])); ne = (math.exp(y[1])+math.exp(y[2])+max(y[5], 0.)*math.exp(-4*y[3]))/CN/((4/11)**(4/3)*Tg**4); X = s.y_events[1][-1][4] if len(s.y_events[1]) else y[4]; return ne, 2*X*corr
if __name__ == "__main__":
    n0, y0 = run(1e-12, .1, .5); c = .247/y0; print("standard: N_eff %.3f Yp(raw) %.4f" % (n0, y0)); chk = {}
    for TRH in (2., 3., 4., 5.96):                          # matter domination before: T_RH as in 2501.01369 eq. (3)
        G = 3*math.sqrt(math.pi**2/90*10.75)*TRH**2/MPm/HB; q = [run(100*.75*15., 1/G, z, T0=15., corr=c) for z in (1., .5)]; chk["%g" % TRH] = q; print("matter era, T_RH %.3g MeV (Gamma=3H), plasma only / half: " % TRH, [(round(a, 3), round(b, 4)) for a, b in q])
    ok = lambda q: 2.4 < q[0] < 3.6 and .235 < q[1] < .255; rows = []; CAP = 30.
    def limit(tau, fem, hard):
        T1 = .859/math.sqrt(tau); g = lambda r: ok(run(r*.75*T1, tau, fem, corr=c, hard=hard)); lo = 1e-4; k = 1e-3
        if not g(1e-4): return 0.
        while k < CAP and g(k): lo = k; k *= 3
        if k >= CAP: return CAP
        hi = k
        for _ in range(5): z = math.sqrt(lo*hi); lo, hi = (z, hi) if g(z) else (lo, z)
        return lo
    from multiprocessing import Pool
    J = [(tau, float(fem), hd) for tau in (.03, .1, .2, .3, .5, .7, 1., 2., 3., 5., 10., 30.) for hd in (1, 0) for fem in ((0., .2, .3, .4, .5, .6, .7, .8, .9) if hd else (.3, .4, .5, .6, .7))]
    def go(j): return limit(*j)
    globals()["go"] = go
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as p: L = p.map(go, J, chunksize=1)
    for tau in sorted(set(j[0] for j in J)):
        T1 = .859/math.sqrt(tau); o = dict(tau_s=tau, T_MeV=T1)
        for hd, nm in ((1, "hard"), (0, "thermal")):
            d = {j[1]: l for j, l in zip(J, L) if j[0] == tau and j[2] == hd}; b = max(d, key=d.get); o["by_split_"+nm] = {"%.1f" % k: v for k, v in d.items()}; o["weakest_"+nm] = d[b]; o["split_"+nm] = b
        o["weakest_limit_in_units_of_radiation"] = o["weakest_hard"]; rows.append(o); print(tau, "hard: %.3g at %.1f" % (o["weakest_hard"], o["split_hard"]), {k: float("%.2g" % v) for k, v in o["by_split_hard"].items()}, "thermal: %.3g at %.1f" % (o["weakest_thermal"], o["split_thermal"]), flush=True)
    json.dump(dict(standard=dict(Neff=n0, Yp_raw=y0, scale=c), low_reheating_check=chk, cap=CAP, rows=rows), open(os.path.join(OUT, "p1_bbn.json"), "w"), indent=0, default=float)
