"""Own halo model and decay laws. Units: length 1/m, mass mu=G M m, H in m, density as rho/(m^2 M_Pl^2). g=y delta/m with rho=m^2 delta^2/2, y^2=8 pi alpha/beta(1/4).
Linear spectra (phi quanta in the background): tables of block D4 at 2, 60, 200, 800 GeV and of block E2 at 2, 60, 1988 GeV (pickles in the scratch directory, made by the project)."""
import os, json, math, pickle, glob, numpy as np
from scipy.special import erfc
OUT = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(OUT, ".."); SC = os.environ["UNI_SCRATCH"]; MP = 2.435e18; GEVS = 6.582e-25; GEVG = 1.7827e-24; BET = math.sqrt(.75); DC = 1.686; MUC = .633; GAM = .0542; UPL = 2.2e16**2/2.435e18
def _tab(f):
    L = pickle.load(open(f, "rb")); m = L["m"]; N, k, D = np.array(L["N"]), np.array(L["k"]), abs(np.array(L["D"])); Oc = np.array(L["Oc"]); dom = np.where(Oc > .9999)[0]; j = dom[int(np.argmin(abs(N[dom]-N[dom[0]]-13)))]; rc = float(L["rho"][j]*Oc[j]*math.exp(3*N[j])); lk = np.log(k); q = np.linspace(lk[0], lk[-1], 5000); d = np.exp(np.interp(q, lk, np.log(D[:, j]+1e-300)))
    R = np.geomspace(.3/math.exp(q[-1]), .25/k[0], 240); s = []
    for r in R: x = r*np.exp(q); w = np.where(x < .03, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/x**3); s.append(math.sqrt(np.trapezoid((d*w)**2, q)))
    s = np.array(s); mu = 4*math.pi/3*rc*R**3/(8*math.pi)*m; p = s.max(); H1 = L["H"][j]/m*(p/DC)**1.5; i = np.where(s > .5*p)[0][-1]; f = (s[i]-.5*p)/(s[i]-s[i+1]); mu1 = mu[i]*(mu[i+1]/mu[i])**f; i5 = np.argmax(Oc > .5); aH = np.exp(N)*np.array(L["H"]); js = range(int(np.argmin(abs(N-N[i5]-2))), int(np.argmin(abs(N-N[i5]-12))), 5)
    sH = float(np.median([np.exp(np.interp(math.log(aH[z]), lk, np.log(D[:, z]+1e-300))) for z in js])); return dict(m_GeV=m*UPL, H1=H1, mu1=mu1, lx=np.log(mu/mu1), s=s/p*DC, Hdom=float(L["H"][i5]/m), first=float(2/3*math.log(L["H"][i5]/m/H1)), sigma_H=sH, table_end=float(N[-1]-N[i5]))
FILES = [("l_1e-14_a4e-21", "d"), ("l_3e-13_a1e-20", "d"), ("l_1e-12_a1e-20", "d"), ("l_4e-12_a1e-20", "d"), ("l_1e-14_a7.2e-22", "e"), ("l_3e-13_a6.5e-22", "e"), ("l_1e-11_a6.5e-22", "e")]
T = [dict(_tab(os.path.join(SC, "work_d_joint/clumps" if w == "d" else "work_e_rem/lin", f+".pkl")), src=w) for f, w in FILES]
USE = sorted([t for t in T if t["src"] == "d"]+[T[-1]], key=lambda t: t["m_GeV"]); _LM = np.log([t["m_GeV"] for t in USE]); XG = np.linspace(-14, 34, 700)
class Halo:
    """halos at mass m (GeV): scales interpolated in ln m, shape of sigma interpolated at fixed mu/mu1; sigma grows as H^(-2/3), sigma(plateau)=1.686 at H1"""
    def __init__(s, m):
        f = lambda k: float(np.interp(math.log(m), _LM, [math.log(t[k]) for t in USE])); s.m = m; s.H1, s.mu1, s.Hdom, s.sH = (math.exp(f(k)) for k in ("H1", "mu1", "Hdom", "sigma_H")); S = np.array([np.interp(XG, t["lx"], np.log(t["s"])) for t in USE]); S = np.where(XG > max(t["lx"][-1] for t in USE), S[:, -1:]*1., S); s.ls = np.array([np.interp(math.log(m), _LM, S[:, i]) for i in range(len(XG))]); hi = min(t["lx"][-1] for t in USE); j = np.searchsorted(XG, hi)-2; s.ls[j:] = s.ls[j]-2/3*(XG[j:]-XG[j])
    def S(s, x): return np.exp(np.interp(x, XG, s.ls))                      # x=ln(mu/mu1)
    def Hc(s, x, nu): return s.H1*(nu*s.S(x)/DC)**1.5
    def size(s, mu, H): r = 178*3*H*H; R = (6*mu/r)**(1/3); return R, np.sqrt(mu/R)
    def x_typ(s, H): """ln(mu/mu1) of the nu=1 halo at H"""; w = DC*(H/s.H1)**(2/3); i = np.where(np.exp(s.ls) > w)[0]; return float(XG[i[-1]]) if len(i) else None
def y_of(al): return math.sqrt(8*math.pi*al/BET)
def g_of(al, m, H, over=178.): return y_of(al)*math.sqrt(2*over*3)*H*MP/m
_g = lambda T: np.interp(np.log(T), np.log([1e-5, 4e-4, 1e-3, .1, .15, .2, .5, 1, 5, 100, 1e3]), [3.36, 5., 10.6, 14., 25, 50, 65, 75, 86, 96, 106.75])
def T_dec(m, al):
    T = .01
    for _ in range(50): T = (90/math.pi**2/_g(T))**.25*math.sqrt(al*m*MP/3)
    return T
def slow(g, R, v): return 1/(1+g*R*np.minimum(1., g/v))
def fast(g, R, v): return np.minimum(np.maximum(1., np.sqrt(g)), 4/(4+g*R*np.minimum(1., g/v))+np.where(g > 1, 11*g*g/R, 0.)+np.where(g > .3, .96*g*(1+np.log(1+R/np.sqrt(np.maximum(g, 1))))/R, 0.))          # with the third term of verify_D3, so the fastest of the project laws
_l = np.linspace(0, 14, 800); _Q = np.exp(-_l)
def left(m, al, g, R, v, law, Ts):
    """share of the clump mass left at Ts (s); r~1/M, v~M, g~M^2"""
    e = law(g*_Q**2, R/_Q, v*_Q); t = GEVS/(al*m)*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(_l))]); return np.interp(np.log(Ts), np.log(t+1e-300), _Q, right=0.)
if __name__ == "__main__":
    f = lambda d: {k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in d.items() if not isinstance(v, np.ndarray)}
    o = [f(t) for t in T]; [print(q) for q in o]
    for m in (2, 7, 26, 60, 200, 800, 2000, 6500): h = Halo(m); R, v = h.size(h.mu1, h.H1); print(m, "H1 %.3g mu1/muc %.3g R %.3g v %.4g mvR %.0f sigma(1e2,1e4,1e8) %s" % (h.H1, h.mu1/MUC, R, v, R*v, [round(float(h.S(math.log(z))), 3) for z in (1e2, 1e4, 1e8)]), "typ mass at e^-2,-5,-10,-15 efolds", ["%.2g" % math.exp(h.x_typ(h.H1*math.exp(-1.5*x))) for x in (2, 5, 10, 15)])
    json.dump(o, open(os.path.join(OUT, "p0_scales.json"), "w"), indent=0)
