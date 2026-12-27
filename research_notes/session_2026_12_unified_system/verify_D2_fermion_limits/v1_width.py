"""Own widths of a Dirac N from spectral functions: N -> lepton + current of mass^2 s. Below 1.8 GeV hadrons through pion, K, two pions (rho+rho' line shape), three pions (a1), eta, omega, phi; normalised to measured tau branchings (from memory). Above: quarks with a QCD factor. Not the formulas list of the builder."""
import json, os, math
import numpy as np
GF, S2, HB = 1.1663788e-5, .2312, 6.582e-25; ML = dict(e=.000511, mu=.10566, tau=1.77693); VUD, VUS = .974, .225
trap = np.trapezoid
def grid(a, b, n=3000): t = (1-np.cos(np.linspace(0, math.pi, n)))/2; return a+(b-a)*t
def G0(M): return GF**2*M**5/192/math.pi**3
def lamh(x, r): return np.sqrt(np.maximum((1-x-r)**2-4*x*r, 0))
def spec(M, ml, s, T, L):
    """12 pi int dx lam^1/2 {[(1-r)^2+x(1+r)-2x^2] ImPi_T+[(1-r)^2-x(1+r)] ImPi_L}"""
    x, r = s/M**2, (ml/M)**2; return 12*math.pi*trap(lamh(x, r)*(((1-r)**2+x*(1+r)-2*x*x)*T+((1-r)**2-x*(1+r))*L), x)
def pair_cc(M, ml, m2):
    if M <= ml+m2: return 0.
    s = grid(max(m2, 1e-6)**2, (M-ml)**2); z = m2**2/s; return spec(M, ml, s, 2/12/math.pi*(1-z)**2*(1+z/2), 2/12/math.pi*(1-z)**2*1.5*z)
def pair_nc(M, mf, gL, gR):
    if M <= 2*mf: return 0.
    s = grid(4*mf**2, M*M); b = np.sqrt(np.maximum(1-4*mf**2/s, 0)); gV, gA = gL+gR, gL-gR; return spec(M, 0., s, (gV**2*b*(1+2*mf**2/s)+gA**2*b**3)/12/math.pi, gA**2*b*6*mf**2/s/12/math.pi)
def one(M, ml, mh, w):
    """narrow state; w=(f/M)^2-type weight: T: 24 pi^2 g^2/(m^2 M^2) for vector, L: 24 pi^2 f^2/M^2 for pseudoscalar, times |V|^2"""
    if M <= ml+mh: return 0.
    x, r = (mh/M)**2, (ml/M)**2; return w/M**2*float(lamh(x, r))*((1-r)**2-x*(1+r))
def onev(M, ml, mh, w):
    if M <= ml+mh: return 0.
    x, r = (mh/M)**2, (ml/M)**2; return w/M**2*float(lamh(x, r))*((1-r)**2+x*(1+r)-2*x*x)
def Fpi2(s):
    def bw(m, g):
        k = lambda q: np.sqrt(np.maximum(q/4-.1382**2, 0)); return m*m/(m*m-s-1j*m*g*(k(s)/k(m*m))**3*m/np.sqrt(s))
    return abs((bw(.775, .149)-.13*bw(1.42, .45))/(1-.13))**2
def v2pi(s): return np.where(s > 4*.1382**2, Fpi2(s)*np.maximum(1-4*.1382**2/s, 0)**1.5/12, 0)
def a3pi(s): m, g = 1.23, .45; return np.where(s > .1764, np.maximum(1-.1764/s, 0)**3*(s/m**2)/((s/m**2-1)**2+(g/m)**2), 0)
def Rv(M, ml, v, thr):
    if M <= ml+thr: return 0.
    s = grid(thr**2, (M-ml)**2); return spec(M, ml, s, v(s)/2/math.pi, 0*s)
MT = 1.777; N2 = 1.43/(VUD**2*Rv(MT, 0., v2pi, .277)); N3 = 1.04/(VUD**2*Rv(MT, 0., a3pi, .42))      # measured ratios to the electron channel, from memory: 25.5/17.8 and 18.5/17.8
PI = 24*math.pi**2/2*.1302**2; K = 24*math.pi**2/2*.1556**2      # f=130 MeV; sin^2 pattern below fixed by the tau test
def parts(M, fl):
    ml = ML[fl]; o = {"3nu": 1.}
    for b in ML:
        if b != fl: o["cc "+b] = pair_cc(M, ml, ML[b])
        o["nu "+b+b] = pair_nc(M, ML[b], -.5+S2+(b == fl), S2)
    o["l pi"] = one(M, ml, .13957, PI*VUD**2)*2/2; o["l K"] = one(M, ml, .49368, K*VUS**2); o["l 2pi"] = VUD**2*N2*Rv(M, ml, v2pi, .277); o["l 3pi"] = VUD**2*N3*Rv(M, ml, a3pi, .42); o["l K*"] = .075*Rv(M, ml, lambda s: .892*.05/((s-.892**2)**2+(.892*.05)**2)*s, .64)/Rv(MT, 0., lambda s: .892*.05/((s-.892**2)**2+(.892*.05)**2)*s, .64)
    o["nu pi0"] = one(M, 0., .13498, PI/2); o["nu eta"] = one(M, 0., .5479, PI/2*(.0817/.1302)**2); o["nu eta'"] = one(M, 0., .9578, PI/2*(.0947/.1302)**2); o["nu 2pi"] = (1-2*S2)**2/2*N2*Rv(M, 0., v2pi, .277); o["nu 3pi"] = .5*N3*Rv(M, 0., a3pi, .42)
    o["nu omega"] = onev(M, 0., .7827, PI/2/.1302**2*(4/3*S2)**2*(.153/.7827)**2); o["nu phi"] = onev(M, 0., 1.0195, PI/2/.1302**2*(4/3*S2-1)**2*(.234/1.0195)**2); return o
def als(Q):
    b0 = 25/12/math.pi if Q > 1.5 else 27/12/math.pi; return .33/(1+.33*b0*2*math.log(Q/1.777))
def quarks(M, fl):
    a = als(M)/math.pi; q = 1+a+5.2*a*a+26.4*a**3; ml = ML[fl]; o = {"3nu": 1.}
    for b in ML:
        if b != fl: o["cc "+b] = pair_cc(M, ml, ML[b])
        o["nu "+b+b] = pair_nc(M, ML[b], -.5+S2+(b == fl), S2)
    o["l ud"] = 3*q*(VUD**2+VUS**2)*pair_cc(M, ml, .05); o["l cs"] = 3*q*pair_cc(M, ml, 1.5)      # charm with an effective threshold
    for n, m, c, t in (("u", .14, 2/3, .5), ("d", .14, -1/3, -.5), ("s", .5, -1/3, -.5), ("c", 1.5, 2/3, .5), ("b", 4.8, -1/3, -.5)): o["nu "+n] = 3*q*pair_nc(M, m, t-c*S2, -c*S2)
    return o
def width(M, fl, mode="auto"): p = quarks(M, fl) if (mode == "q" or mode == "auto" and M > 1.5) else parts(M, fl); return G0(M)*sum(p.values())
if __name__ == "__main__":
    B = json.load(open("/home/user/vmf/research_notes/session_2026_12_unified_system/D2_fermion_limits/l1_lifetime.json"))["rows"]; o = dict(test_muon_phase_space=[pair_cc(1., .3, .2), pair_cc(1., .2, .3)], test_mass_function=[pair_cc(1., 0., .3), 1-8*.09+8*.09**3-.09**4-12*.09**2*math.log(.09)], tau_pi_over_e=one(MT, 0., .13957, PI*VUD**2), tau_pi_measured_from_memory=10.8/17.8, rows=[]); print(o)
    for r in B:
        M = r["M_GeV"]
        if .3 <= M <= 15:
            for f in ML:
                w = r[f]["c_eff"]*G0(M); d = dict(M=M, flavour=f, builder=w, own_exclusive=width(M, f, "x") if M < 1.8 else None, own_quarks=width(M, f, "q") if M >= .9 else None, U2_for_Gmin_own=4.77e-23/width(M, f)); o["rows"].append(d); print("%.3f %-3s builder %.3e  excl/b %s quark/b %s U2min %.2e" % (M, f, w, d["own_exclusive"] and round(d["own_exclusive"]/w, 3), d["own_quarks"] and round(d["own_quarks"]/w, 3), d["U2_for_Gmin_own"]))
    json.dump(o, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v1_width.json"), "w"), indent=0)
