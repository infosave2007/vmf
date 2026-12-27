"""Own map: lower edge in m, alpha interval, variants; loop edge; seesaw crossing; bound on N_eff; estimates of thermalisation, thermal mass and critical linear source."""
import json, os, math, sys
import numpy as np
from scipy.optimize import brentq
sys.dont_write_bytecode = True
from v1_width import width
from v3_chain import solve, need, marks, GM, MPL
HERE = os.path.dirname(os.path.abspath(__file__)); LB = json.load(open(HERE+"/v2_read.json"))["lab"]; CH0 = .5*MPL
u = lambda y: 10**(-(y-63.5)/109.13)      # figure 10 of 2311.00033: one decade is 109.13 pixels, 1 at 63.5
# upper region of the supernova limit, own reading (M_GeV, top, bottom in pixels); electron: tau region or none
SN = {"tau": np.array([(.42, 681, 1076), (.45, 704, 1049), (.47, 718, 1031), (.5, 743, 985), (.52, 760, 992), (.55, 783, 961), (.57, 815, 940), (.58, 835, 917)]), "mu": np.array([(.42, 684, 1113), (.45, 705, 1084), (.47, 713, 1065), (.5, 739, 1041), (.52, 748, 1025), (.55, 768, 992), (.57, 781, 969), (.58, 788, 955), (.59, 794, 937), (.6, 806, 920), (.61, 830, 900)])}
def lab(f, M): x = np.array([float(k) for k in LB[f]]); y = np.array([v["own"] for v in LB[f].values()]); return float(np.exp(np.interp(math.log(M), np.log(x), np.log(y))))
def free(f, M, lo, hi, sn):
    """widest free piece in decades"""
    g = {"tau": "tau", "mu": "mu", "e": "tau"}[f]; S = SN[g]
    if not sn or (sn == "no e" and f == "e") or M > S[-1, 0]*1.017: return math.log10(hi/lo)
    if M < S[0, 0]: return -9.
    t, b = (u(np.interp(M, S[:, 0], S[:, i])) for i in (1, 2)); return max(math.log10(hi/max(lo, t)), math.log10(min(hi, b)/lo))
WT = {}
def W(M, f):
    if f not in WT: g = np.geomspace(.42, 1.5, 60); WT[f] = (np.log(g), np.log([width(float(x), f) for x in g]))
    return float(np.exp(np.interp(math.log(M), *WT[f])))
def m_lo(f, frac=.45, labf=1., sn=True, dec=1., fac=1.5, gn=1.05, gmin=GM):
    M = np.geomspace(.42, 1.49, 400); ok = np.array([free(f, x, gn*gmin/W(x, f), lab(f, x)/labf, sn) >= dec for x in M]); i = len(M)
    best = None
    for a in range(len(M)):
        if ok[a]:
            b = a
            while b+1 < len(M) and ok[b+1]: b += 1
            if M[b]/M[a] >= fac: best = M[a]; break
    return None if best is None else float(best*fac/frac)
def loop(m, al, M, scale=None, mass_at="zero"):
    """Dirac N, M_eff^2=M^2+y^2 d^2 (pseudoscalar): V1=-(4/64 pi^2) M_eff^4 (ln M_eff^2/scale^2-3/2); value at zero subtracted, mass term subtracted at zero field or at the amplitude; ratio to m^2 chi_0^2/2"""
    be = math.sqrt(1-4*M*M/m/m); y2 = 8*math.pi*al/be; Q = (scale or m)**2; V = lambda d: -(4/64/math.pi**2)*(M*M+y2*d*d)**2*(math.log((M*M+y2*d*d)/Q)-1.5); d = CH0
    s = y2*-(4/64/math.pi**2)*(2*M*M*(math.log(M*M/Q)-1.5)+M*M) if mass_at == "zero" else (V(1e-3*d)-V(0))/(1e-6*d*d); return (V(d)-V(0)-s*d*d)/(m*m*d*d/2)
def a_loop(m, M, **k): return 10**brentq(lambda q: abs(loop(m, 10**q, M, **k))-.1, -25, -14) if abs(loop(m, 1e-14, M, **k)) > .1 else None
if __name__ == "__main__":
    o = {}; V = {"main": {}, "no supernova for e": dict(sn="no e"), "no supernova": dict(sn=False), "lab/2": dict(labf=2.), "lab/3": dict(labf=3.), "lab/10": dict(labf=10.), "M_N<0.40m": dict(frac=.40), "M_N<0.35m": dict(frac=.35), "M_N<0.48m": dict(frac=.48), "M_N<0.40m, lab/3": dict(frac=.4, labf=3.), "factor 2 in M_N": dict(fac=2.), "2 decades": dict(dec=2.), "hadronic 95 percent (Gamma_min x1.12)": dict(gmin=1.12*GM)}
    o["m_lower_edge_GeV"] = {k: {f: m_lo(f, **v) for f in ("e", "mu", "tau")} for k, v in V.items()}
    for k, v in o["m_lower_edge_GeV"].items(): print(k, {a: b and round(b, 3) for a, b in v.items()})
    o["loop_edge"] = [dict(m=m, x=x, main=a_loop(m, x*m), scale_MN=a_loop(m, x*m, scale=x*m), mass_at_amplitude=a_loop(m, x*m, mass_at="amp")) for m in (1.6, 2., 5., 10., 26.) for x in (.3, .45)]
    for r in o["loop_edge"]: print(r)
    o["seesaw_enough_above"] = {f: brentq(lambda M: math.log(width(M, f)*5e-11/M/GM), .5, 3) for f in ("e", "mu", "tau")}; print(o["seesaw_enough_above"])
    # neutrinos: share of energy released after decoupling at T_d, single decay with Gamma_min; no exchange afterwards, full coupling before
    x, T, X, rr, Q, d = solve(1., None, 1., n=3000); i = int(np.argmax(T)); r = []
    for Td in (2.3, 3.0, 3.5, 4.5):
        e = float(np.trapezoid(np.where(T < Td, Q/rr, 0)[i:], x[i:])); r.append(dict(T_d=Td, released_over_radiation=e, dN={str(f): 3.044*((1+f*e/(5.25/10.75))/(1+(1-f)*e/(5.5/10.75))-1) for f in (0., .28, .37, .66, 1.)}))
    o["neff_bound_at_edge"] = r; [print(z) for z in r]
    # thermalisation of N through mixing at the lower and upper alpha edge, rate 10 G_F^2 T^5 U^2 (from memory), H=rho_r/(1.2 Gamma M^2)
    th = []
    for m, al in ((2., 4.8e-23), (2., 2e-20), (25., 3.8e-24), (25., 3e-19)):
        T = np.geomspace(.3*m/2, 80, 400); G = al*m; H = np.maximum(math.pi**2/30*np.where(T > 1, 80, 60)*T**4/(1.2*G*MPL**2), np.sqrt(math.pi**2*80/90)*T**2/MPL); th.append(dict(m=m, alpha=al, U2_equilibrium_above=float(1/np.trapezoid(10*1.3605e-10*T**5/H*8/3, np.log(T))), damping_T_eq_m=float(1.2*G**2*MPL**2/(math.pi**2/30*75*m**4)*3/8*1.67/2.5)))
    o["thermalisation"] = th; [print(z) for z in th]
    json.dump(o, open(HERE+"/v5_map.json", "w"), indent=0, default=float)
