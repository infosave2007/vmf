"""V4, V6. Allowed M_N and U^2 with the width of N from the checker of D2 (spectral functions, not the list of the builder), own chain (momentum history on a grid), own reading of laboratory and supernova limits (checker of D2). Loop and blocking with own formulas.
Chain: delta decays with G, N with G_N M/E; criterion (rho_delta+rho_N)/rho_r at T=1 to 3 MeV not above that of a single decay with 4.77e-23 GeV."""
from v1_modes import *
from scipy.optimize import brentq
import importlib.util
def load(name, path): sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D2V = os.path.join(ROOT, "verify_D2_fermion_limits"); vw = load("vw", os.path.join(D2V, "v1_width.py")); LAB = json.load(open(os.path.join(D2V, "v2_read.json")))["lab"]; GM = 4.77e-23
px = lambda q: 10**(-(q-63.5)/109.13)
SN = dict(tau=np.array([(.42, 681, 1076), (.45, 704, 1049), (.47, 718, 1031), (.5, 743, 985), (.52, 760, 992), (.55, 783, 961), (.57, 815, 940), (.58, 835, 917)]), mu=np.array([(.42, 684, 1113), (.45, 705, 1084), (.47, 713, 1065), (.5, 739, 1041), (.52, 748, 1025), (.55, 768, 992), (.57, 781, 969), (.58, 788, 955), (.59, 794, 937), (.6, 806, 920), (.61, 830, 900)])); SN["e"] = SN["tau"]
def lab(f, M): x = np.array([float(k) for k in LAB[f]]); y = np.array([v["own"] for v in LAB[f].values()]); return float(np.exp(np.interp(math.log(M), np.log(x), np.log(y))))   # above 1.5 GeV held constant
def sn(f, M):
    S = SN[f]
    if M > S[-1, 0]*1.017 or M < S[0, 0]: return None
    t, b = (px(np.interp(M, S[:, 0], S[:, i])) for i in (1, 2)); return b, t      # excluded between
KT = math.pi**2/30*10.75
def chain(gd, gN, boost, n=1100, span=None):
    """units GM=1, M_Pl=1: 3H^2=rho, rho_r=KT T^4/(M_Pl GM)^2. Particles born in bin j carry e=sqrt(1/b^2+u^2 (a_j/a)^2)"""
    lo = 60*gd; hi = .003; N = np.linspace(0, math.log(lo/hi)/1.6+1, n); h = N[1]-N[0]; H = lo; rd = 3*lo**2; rr = 1e-3*rd; num = np.zeros(n); b2 = 1/boost**2; u2 = 1-b2; a = np.exp(N); T, R = [], []
    for i in range(n-1):
        am = a[i]*math.exp(h/2)
        for _ in range(2):
            dt = h/H; r1 = rd*math.exp(-3*h-gd*dt); made = rd*(1-math.exp(-gd*dt))*math.exp(-1.5*h)
            if gN is None: s, nn, rN = made, num, 0.
            else:
                e = np.sqrt(b2+u2*(a[:i]/am)**2); z = 1-np.exp(-gN/boost/e*dt); s = float(np.sum(num[:i]*z*e))/am**3; q = -math.expm1(-gN/boost*dt)/(gN/boost*dt) if gN/boost*dt > 1e-8 else 1.; s += made*(1-q); nn = num.copy(); nn[:i] *= 1-z; nn[i] = made*q*am**3; rN = float(np.sum(nn[:i+1]*np.sqrt(b2+u2*(a[:i+1]/a[i+1])**2)))/a[i+1]**3
            r2 = rr*math.exp(-4*h)+s*math.exp(-2*h); H2 = math.sqrt((r1+rN+r2)/3); Hn = math.sqrt(H2*(math.sqrt((rd+(R[-1][1] if R else 0.)+rr)/3))); H = Hn
        rd, rr, num = r1, r2, nn; H = H2; T.append((rr/KT)**.25*math.sqrt(MPL*GM)*1e3); R.append((rd+rN, rN, rr))
        if T[-1] < .5: break
    T = np.array(T); R = np.array(R); i = int(np.argmax(T)); return np.array([math.exp(np.interp(-math.log(t), -np.log(T[i:]), np.log(np.maximum(R[i:, 0]/R[i:, 2], 1e-290)))) for t in (3., 2.5, 2., 1.5, 1.)])
_r = {}
def need(gd, boost):
    """smallest rest width of N in units of GM"""
    if "ref" not in _r: _r["ref"] = chain(1., None, 1.)
    k = (round(gd, 3), round(boost, 3))
    if k not in _r:
        f = lambda l: float(np.max(np.log(chain(gd, math.exp(l), boost)/_r["ref"]))); lo, hi = -1., math.log(boost)+4.
        if f(hi) > 0: _r[k] = None
        elif f(lo) < 0: _r[k] = math.exp(lo)
        else:
            for _ in range(11): c = (lo+hi)/2; lo, hi = (lo, c) if f(c) < 0 else (c, hi)
            _r[k] = math.exp(hi)
    return _r[k]
def loop(m, al, M):
    """Dirac N, M_eff^2=M^2+y^2 d^2, V=-(1/16 pi^2) M_eff^4 ln(M_eff^2/m^2)+..., value, slope in d^2 at zero removed; over m^2 d^2/2 at chi_0"""
    y2 = y_of(m, al, M)**2; mG = m*UNIT; D = (.5*MPL)**2; f = lambda s: (M*M+y2*s)**2*math.log((M*M+y2*s)/mG**2); s0 = y2*(2*M*M*math.log(M*M/mG**2)+M*M); return -(f(D)-f(0.)-s0*D)/16/math.pi**2/(mG**2*D/2)
def blocking(m, al, M):
    """change of e-folds from Pauli blocking: occupation of the shell f0=24 pi^2 (G/m)(H/m)(M_Pl/m)^2 rho_delta/rho /beta^2 (Boltzmann shell, own derivation: rate of filling n_N/(phase space passed by redshift)"""
    mG = m*UNIT; b = beta(M/mG); c = al*MPL/mG/b
    def run(on):
        def f(n, y): rd, rr = math.exp(y[0]-3*n), y[1]*math.exp(-4*n); H = math.sqrt((rd+rr)/3); f0 = 24*math.pi**2*c*c*H*rd/(rd+rr); g = -math.expm1(-f0)/f0 if on and f0 > 1e-9 else 1.; return [-g/H, g*rd*math.exp(4*n)/H]
        e = lambda n, y: y[0]+60; e.terminal = True; r = solve_ivp(f, (0, 60), [math.log(3e4), 1.], method="LSODA", rtol=1e-9, atol=1e-10, events=e); return math.log(r.y[1, -1])/4
    return run(True)-run(False)
