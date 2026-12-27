"""Rest widths of N (Dirac, no charge-conjugate channels) for U_alpha^2=1. Formulas (3.1)-(3.11) and tables 3, 7, 8, 9 of arXiv:1805.08567; W, Z virtuality and Higgs channel added by hand."""
import math, functools
import numpy as np
from scipy.integrate import quad
GF, S2W, HS, MW, GW, MZ, GZ, MH, MPL = 1.1663788e-5, .23122, 6.582119569e-25, 80.37, 2.085, 91.19, 2.495, 125.2, 2.435e18
ML = {"e": .000511, "mu": .10566, "tau": 1.77693}; V = dict(ud=.974, us=.225, ub=.00409, cd=.220, cs=.995, cb=.0405); MQ = dict(u=.0022, d=.0047, s=.095, c=1.27, b=4.18)
lam = lambda a, b, c: a*a+b*b+c*c-2*a*b-2*a*c-2*b*c
def I3(xu, xd, xl):
    if xu+xd+xl >= 1: return 0.
    f = lambda x: 1/x*(x-xl**2-xd**2)*(1+xu**2-x)*math.sqrt(max(lam(x, xl**2, xd**2)*lam(1, x, xu**2), 0.)); return 12*quad(f, (xd+xl)**2, (1-xu)**2, limit=200)[0]
def alpha_s(q):
    """two loops, matched at the quark masses, alpha_s(M_Z)=0.118"""
    a, mu = .118, 91.19; steps = [(5, 4.18), (4, 1.27), (3, .7)] if q < 91.19 else [(5, 1e4)]
    for nf, th in steps:
        t = max(q, th) if q < 91.19 else q; b0, b1 = (33-2*nf)/12/math.pi, (153-19*nf)/24/math.pi**2; n = 200; h = 2*math.log(t/mu)/n
        for _ in range(n): k = -a*a*(b0+b1*a); a2 = a+h*k/2; a += h*(-a2*a2*(b0+b1*a2))
        mu = t
        if q < 91.19 and t == q: break
    return a
def qcd(M): a = alpha_s(max(M, 1.))/math.pi; return a+5.2*a*a+26.4*a**3
@functools.lru_cache(None)
def prop(M, MB, GB):
    """mean of the boson propagator squared over the massless spectrum of the virtuality"""
    r = (M/MB)**2; g = (GB/MB)**2
    if r < 1e-3: return 1.
    f = lambda y: 2*(1-y)**2*(1+2*y)/((1-y*r)**2+g); p = 1/r; pts = [0, 1]+[z for z in (p*(1-10*GB/MB), p*(1-2*GB/MB), p, p*(1+2*GB/MB), p*(1+10*GB/MB)) if 0 < z < 1]; pts.sort()
    return sum(quad(f, a, b, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))
def nc(x, C1, C2):
    if 2*x >= 1: return 0.
    s = math.sqrt(1-4*x*x); 
    L = math.log((1-3*x*x-(1-x*x)*s)/(x*x*(1+s))) if x > .03 else (4*math.log(x) if x > 0 else 0.)     # small x: leading term, the difference 1-3x^2-... loses digits
    return C1*((1-14*x**2-2*x**4-12*x**6)*s+12*x**4*(x**4-1)*L)+4*C2*(x*x*(2+10*x*x-12*x**4)*s+6*x**4*(1-2*x*x+2*x**4)*L)
CU = (.25*(1-8/3*S2W+32/9*S2W**2), S2W/3*(4/3*S2W-1)); CD = (.25*(1-4/3*S2W+8/9*S2W**2), S2W/6*(2/3*S2W-1)); CL = (.25*(1-4*S2W+8*S2W**2), S2W/2*(2*S2W-1)); CS = (.25*(1+4*S2W+8*S2W**2), S2W/2*(2*S2W+1))
PC = [("pi+", .13957, .1302, "ud"), ("K+", .49368, .1556, "us"), ("D+", 1.86966, .212, "cd"), ("Ds+", 1.96835, .249, "cs"), ("B+", 5.2793, .187, "ub"), ("Bc", 6.2745, .434, "cb")]
VC = [("rho+", .77526, .162, "ud"), ("D*+", 2.01026, .535, "cd"), ("Ds*+", 2.1122, .650, "cs")]
P0 = [("pi0", .13498, .1302), ("eta", .54786, .0817), ("eta'", .95778, .0947), ("eta_c", 2.9839, .237)]
V0 = [("rho0", .77526, .162, 1-2*S2W), ("omega", .78266, .153, 4/3*S2W), ("phi", 1.01946, .234, 4/3*S2W-1), ("J/psi", 3.0969, 1.29, 1-8/3*S2W)]
@functools.lru_cache(None)
def parts(M, fl):
    """dict channel: width in GeV for U^2=1"""
    G0 = GF**2*M**5/192/math.pi**3; o = {}; pw, pz = prop(M, MW, GW), prop(M, MZ, GZ); ml = ML[fl]; ch = "u c".split(); dn = "d s b".split()
    o["3nu"] = GF**2*M**5/768/math.pi**3*4*pz
    for b in ML:
        if b != fl: o[f"l {b} nu"] = G0*I3(ML[b]/M, 0., ml/M)*pw     # l_alpha + l_beta nu_beta
        o[f"nu {b}{b}"] = G0*nc(ML[b]/M, *(CS if b == fl else CL))*(pw if b == fl else pz)
    if M < 1.:
        for n, mh, f, q in PC:
            xh, xl = mh/M, ml/M
            if xh+xl < 1: o["l "+n] = GF**2*f*f*V[q]**2*M**3/16/math.pi*((1-xl**2)**2-xh**2*(1+xl**2))*math.sqrt(lam(1, xh**2, xl**2))
        for n, mh, g, q in VC:
            xh, xl = mh/M, ml/M
            if xh+xl < 1: o["l "+n] = GF**2*g*g*V[q]**2*M**3/16/math.pi/mh**2*((1-xl**2)**2+xh**2*(1+xl**2)-2*xh**4)*math.sqrt(lam(1, xh**2, xl**2))
        for n, mh, f in P0:
            if mh < M: o["nu "+n] = GF**2*f*f*M**3/32/math.pi*(1-(mh/M)**2)**2
        for n, mh, g, k in V0:
            if mh < M: o["nu "+n] = GF**2*k*k*g*g*M**3/32/math.pi/mh**2*(1+2*(mh/M)**2)*(1-(mh/M)**2)**2
    else:
        c = 1+qcd(M)
        for u in ch:
            for d in dn: o[f"l {u}{d}"] = 3*c*V[u+d]**2*G0*I3(MQ[u]/M, MQ[d]/M, ml/M)*pw
        for q in MQ: o[f"nu {q}{q}"] = 3*c*G0*nc(MQ[q]/M, *(CU if q in "uc" else CD))*pz
    if M > MH: o["nu h"] = GF*M**3/16/math.sqrt(2)/math.pi*(1-(MH/M)**2)**2
    return o
isq = lambda k: any(k.endswith(x) for x in ("ud", "us", "ub", "cd", "cs", "cb", "uu", "dd", "ss", "cc", "bb")) or any(n[0] in k for n in PC+VC+P0+V0)
def width(M, fl): return sum(parts(M, fl).values())
def tab(fl, _c={}):
    """log-log interpolation of the width, 1 GeV step kept"""
    if fl not in _c:
        g = np.concatenate([np.geomspace(.1, .99999, 160), np.geomspace(1., 250, 200)]); _c[fl] = (np.log(g), np.log([width(float(x), fl) for x in g]))
    return _c[fl]
def W(M, fl): a, b = tab(fl); return np.exp(np.interp(np.log(M), a, b))
