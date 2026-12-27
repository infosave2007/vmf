"""Own halo scales, decay law of clumps, limits, delay, late energy. Units: length 1/m, mass mu=G M m, H in m, density in m^2 M_Pl^2 (rho=delta^2/2). g=y delta/m.
Input data of the project: linear tables with phi quanta (pickles), shares of the N-body runs, pion and hadronic curves (by eye). Everything else is own."""
import os, json, math, pickle, numpy as np
from scipy.special import erfc
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(HERE, ".."); SC = os.environ["UNI_SCRATCH"]; MP = 2.435e18; HB = 6.582e-25; BE = math.sqrt(.75); DC = 1.686; MUC = .633; UNIT = 2.2e16**2/MP
def _load(f):
    L = pickle.load(open(os.path.join(SC, f), "rb")); m = L["m"]; N, k, D, Oc, H = (np.array(L[z]) for z in ("N", "k", "D", "Oc", "H")); i = int(np.argmax(Oc > .5)); j = int(np.argmin(abs(N-N[i]-15))); lk = np.log(k); q = np.linspace(lk[0], lk[-1], 8000); d = np.exp(np.interp(q, lk, np.log(abs(D[:, j])+1e-300))); rc = 3*H[j]**2*Oc[j]/m**2
    R = np.geomspace(.15/k[-1], .3/k[0], 260); s = np.empty(len(R))
    for a, r in enumerate(R): x = r*np.exp(q); w = np.where(x < .03, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-9)**3); s[a] = math.sqrt(np.trapezoid((d*w)**2, q))
    p = s.max(); mu = rc*(R*math.exp(N[j])*m)**3/6; a = np.where(s > p/2)[0][-1]; f = (s[a]-p/2)/(s[a]-s[a+1]); m1 = math.exp(math.log(mu[a])+f*math.log(mu[a+1]/mu[a])); aH = np.exp(N)*H; sh = [np.exp(np.interp(math.log(aH[z]), lk, np.log(abs(D[:, z])+1e-300))) for z in range(np.argmin(abs(N-N[i]-3)), np.argmin(abs(N-N[i]-11)))]
    return dict(m=m*UNIT, H1=H[j]/m*(p/DC)**1.5, mu1=m1, x=np.log(mu/m1), s=np.log(s/p*DC), Hd=H[i]/m, sH=float(np.median(sh)))
_c = os.path.join(SC, "work_verify_e_close", "tab.pkl")
if os.path.exists(_c): TAB = pickle.load(open(_c, "rb"))
else: TAB = [_load(f) for f in ("work_e_rem/lin/l_1e-14_a7.2e-22.pkl", "work_e_rem/lin/l_3e-13_a6.5e-22.pkl", "work_d_joint/clumps/l_1e-12_a1e-20.pkl", "work_d_joint/clumps/l_4e-12_a1e-20.pkl", "work_e_rem/lin/l_1e-11_a6.5e-22.pkl")]; pickle.dump(TAB, open(_c, "wb"))
LM = np.log([t["m"] for t in TAB]); XX = np.linspace(-14, 40, 900)
def _shape(t):
    e = t["x"][-1]-.7; y = np.interp(XX, t["x"], t["s"]); return np.where(XX > e, np.interp(e, t["x"], t["s"])-2/3*(XX-e), y)
_S = np.array([_shape(t) for t in TAB])
class H:
    def __init__(s, m, fH=1., fM=1.):
        q = lambda k: math.exp(np.polyval(np.polyfit(LM, np.log([t[k] for t in TAB]), 2), math.log(m))); s.m = m; s.H1, s.mu1, s.Hd, s.sH = q("H1")*fH, q("mu1")*fM, q("Hd"), q("sH"); s.ls = np.array([np.interp(math.log(m), LM, _S[:, i]) for i in range(len(XX))])
    def S(s, x): return np.exp(np.interp(x, XX, s.ls))
    def coll(s, x, nu): return s.H1*(nu*s.S(x)/DC)**1.5                       # H when a halo of mu1*e^x and height nu collapses
def size(mu, h): R = (6*mu/(534*h*h))**(1/3); return R, np.sqrt(mu/R)
yy = lambda al: math.sqrt(8*math.pi*al/BE)
def gg(al, m, h, over=1.): return yy(al)*np.sqrt(2*534*over)*h*MP/m
_gt, _gv = np.log([1e-5, 4e-4, 1e-3, .1, .15, .2, .5, 1, 5, 100, 1e3]), [3.36, 5., 10.6, 14., 25, 50, 65, 75, 86, 96, 106.75]
def Tdec(m, al):
    T = .01
    for _ in range(60): T = (90/math.pi**2/np.interp(math.log(T), _gt, _gv))**.25*math.sqrt(al*m*MP/3)
    return T
def count(g, R, v):
    """rate over Gamma if every outgoing state of N is filled once"""
    n = 3*BE/(math.pi*g*g*R)*(1.5*np.minimum(g, 1.)+3*v); w = np.where(g > .3, .5+1.5*g, 0.); return n, 6/math.pi/BE*w**4/(g*g*R)
def quick(g, R, v): n, b = count(g, R, v); return np.minimum(np.maximum(1, np.sqrt(g)), 2*n/(1+2*n)+2*b)
def slow(g, R, v): return 1/(1+g*R*np.minimum(1, g/v))
ZL = np.linspace(0, 13, 260); QL = np.exp(-ZL)
def left(m, al, g, R, v, law, t):
    """share left at times t; g, R, v arrays of any shape; adiabatic expansion R~1/M"""
    g, R, v = (np.asarray(a, float)[..., None] for a in (g, R, v)); r = 1/law(g*QL**2, R/QL, v*QL); T = np.concatenate([np.zeros(r.shape[:-1]+(1,)), np.cumsum((r[..., 1:]+r[..., :-1])/2*np.diff(ZL), -1)], -1)*HB/(al*m); out = np.empty(r.shape[:-1]+(len(t),)); lt = np.log(t)
    for i in np.ndindex(r.shape[:-1]): out[i] = np.interp(lt, np.log(T[i]+1e-300), QL, right=0.)
    return out
TS = np.geomspace(.03, 1e6, 110); li = lambda t, a, b: np.exp(np.interp(np.log(t), np.log(a), np.log(b))); Tph = lambda t: 1e-3*np.where(t < 3, .859, 1.149)/np.sqrt(t)
LT = [.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6]; LEP = [1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12]; HAD = [1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14]
PI = json.load(open(os.path.join(BASE, "verify_E2_remnants", "v5_pions.json")))
def Lweak(kind="own"):
    if kind == "own": d = json.load(open(os.path.join(HERE, "v1_limit.json")))["rows"]; r = li(TS, [q["tau_s"] for q in d], [q["weakest"] for q in d]); r = np.where(TS < .1, 1e9, r)
    elif kind == "builder": d = json.load(open(os.path.join(BASE, "E4_closure", "p1_bbn.json")))["rows"]; r = li(TS, [q["tau_s"] for q in d], [q["weakest_limit_in_units_of_radiation"] for q in d])
    else: r = np.where(TS < .1, 1e9, np.where(TS < 1, 1., .05))
    w = .75*Tph(TS)*r; return np.where(TS > 1e4, np.minimum(w, 2*li(TS, LT, LEP)), w)
def Lstrong(m):
    b = np.where(TS < .1, 1e9, np.minimum(Lweak("E2"), li(TS, PI["t"], PI["limit_per_entropy"])*m/.9)); return np.where((TS >= .1) & (m > 4.2), np.minimum(b, li(TS, LT, HAD)), b)
def _bins(f): return [(math.exp(b["ln_rho"]), b["M"], b["share"], b["group"]) for b in json.load(open(os.path.join(BASE, f)))["bins"] if b["share"] > 1e-4]
RUNS = {"E2": _bins("E2_remnants/s2_shares.json"), "verify_E2": _bins("verify_E2_remnants/v1_bins_A.json")}
def low(h, al, run="E2", law=quick, L=None, div=10., loss=0.):
    """excess of the lower estimate over the limit. loss: EXTRAPOLATION, extra exp(-loss*(e-folds from ln a=2 to the decay))"""
    B = RUNS[run]; m = h.m; L = Lweak() if L is None else L; r, M, sh = (np.array([b[i] for b in B]) for i in range(3)); R0, v0 = size(h.mu1*M, h.H1*np.sqrt(r)); q = sh[:, None]*np.maximum(left(m, al, gg(al, m, h.H1*np.sqrt(r)), R0, v0, law, TS)-np.exp(-TS*al*m/HB), 0); G = [b[3] for b in B]; best = np.max([q[[i for i, z in enumerate(G) if z == k]].sum(0) for k in set(G)], 0); e = .75*Tdec(m, al)*best/div*math.exp(-loss*max(2/3*math.log(h.H1/al)-2, 0))/L; j = int(np.argmax(e)); return float(e[j]), float(TS[j])
NU = np.array([.3, .6, 1., 1.4, 1.8, 2.2, 2.6, 3., 3.5, 4., 4.6, 5.3, 6., 7.]); XI = np.array([1., .4, .15, .05, .015, .004, .001])
def high(h, al, law=slow, L=None, kinds=("halo",)):
    """upper estimate: at each mass, matter distributed over heights nu (erfc) and over shells of an r^-1.5 profile; density of the collapse epoch kept for ever; all of it retained. Largest over mass"""
    m = h.m; L = Lstrong(m) if L is None else L; base = np.exp(-TS*al*m/HB); E = .75*Tdec(m, al); x = np.arange(-3., 24., 1.5); F = erfc(NU/math.sqrt(2)); dF = np.append(F[:-1]-F[1:], F[-1]); dM = np.append(XI[:-1]**1.5-XI[1:]**1.5, XI[-1]**1.5); X, N, Z = np.meshgrid(x, NU, XI, indexing="ij"); hc = h.coll(X, N); R, v = size(h.mu1*np.exp(X), hc); w = dF[None, :, None]*dM[None, None, :]*(hc > al)
    # upper side: a bin of nu carries the density of its upper edge
    q = left(m, al, gg(al, m, hc)*Z**-.75, R*Z, v*Z**.25, law, TS); s = np.maximum(q-base, 0)*w[..., None]; e = s.sum((1, 2))*E/L; return float(e.max())
def stars_late(h, al, share, factor=.5):
    """energy left in stars of any mass up to the critical one, coherent star, own counting law times factor"""
    m = h.m; lam = np.geomspace(.003, MUC/2.062, 14); g = yy(al)*2*lam**2*MP/m; q = left(m, al, g, 1.83/lam, np.ones(14), lambda a, b, c: np.minimum(factor*sum(count(a, b, 0*c)), np.maximum(1, np.sqrt(a))), TS); e = share*np.maximum(q-np.exp(-TS*al*m/HB), 0)*.75*Tdec(m, al)/Lstrong(m); return float(e.max())
def delay(al, m, hh, f, law, conc=0):
    """relative delay of the time when half of the energy is left; halos of share f that formed at H=hh Gamma"""
    h0 = hh*al; X0 = 1/(h0*math.sqrt(89.))                                    # R/v
    if conc: u = lambda z: np.log1p(z)-z/(1+z); r = np.geomspace(1e-3, 1, 120); M = u(conc*r)/u(conc); w = np.append(M[0], np.diff(M)); c = np.append(r[0], np.sqrt(r[1:]*r[:-1])); od = conc**3/3/u(conc)/(conc*c*(1+conc*c)**2); vv = np.sqrt(u(conc*c)/u(conc)/c)
    else: w, c, od, vv = np.ones(1), np.ones(1), np.ones(1), np.ones(1)
    g = gg(al, m, h0, od); v = 1e-3*vv; R = X0*1e-3*c; e = law(g, R, v) if law is slow else np.minimum(1, quick(g, R, v)); lo, hi = 0., 1e8
    for _ in range(100): t = .5*(lo+hi); lo, hi = (t, hi) if f*np.sum(w*np.exp(-np.minimum(t*e, 700)))+(1-f)*math.exp(-min(t, 700)) > .5*(f*w.sum()+1-f) else (lo, t)
    return lo/math.log(2)-1
if __name__ == "__main__":
    for t in TAB: print({k: float("%.4g" % v) for k, v in t.items() if not isinstance(v, np.ndarray)})
    for m in (2, 60, 6500): h = H(m); R, v = size(h.mu1, h.H1); print(m, "H1 %.3g mu1 %.3g R %.3g v %.3g Tdec(1e-20) %.3g" % (h.H1, h.mu1, R, v, Tdec(m, 1e-20)))
