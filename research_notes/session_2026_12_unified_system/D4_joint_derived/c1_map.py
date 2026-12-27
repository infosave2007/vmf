"""Allowed M_N and U^2 at every (m, alpha) with the derived law: decay chain, laboratory, supernovae, scatter of chi_0 with the relic-neutrino mass, one-loop potential, Pauli blocking. Uses the width of N and the chain table of D2 (confirmed by its checker), the stronger laboratory reading of the two.
alpha = Gamma/m, y^2=8 pi alpha/beta."""
import os, sys
sys.dont_write_bytecode = True; _d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "D2_fermion_limits"); sys.path.insert(0, _d); import l6_map as L6; sys.path.remove(_d)      # before dj: another directory also has an edges.py
from dj import *
D4 = os.path.dirname(os.path.abspath(__file__)); TB = L6.table(); GMIN = L6.GMIN; HB3 = (1.97327e-14)**3; MPG = MP
V2 = json.load(open(os.path.join(ROOT, "verify_D2_fermion_limits", "v2_read.json")))["lab"]; FL = ("e", "mu", "tau"); MNU = dict(e=.0037e-9, mu=.030e-9, tau=.0245e-9)     # GeV
bet = lambda x: np.sqrt(np.maximum(1-4*x*x, 1e-12))
def lab(f, M):
    a = L6.lab(f, M); x = np.array([float(k) for k in V2[f]]); y = np.array([v["own"] for v in V2[f].values()]); b = np.exp(np.interp(np.log(M), np.log(x), np.log(y))); return np.where((M >= x[0]) & (M <= x[-1]), np.minimum(a, b), a)
def table(tag="main", fits=None):
    """m, efolds to the release, and mu needed for the scatter limit: worst of the fits"""
    r = [x for x in json.load(open(os.path.join(D4, "b1_%s.json" % tag)))["rows"] if "fail" not in x and (fits is None or x["fit"] in fits)]; mu = np.array(json.load(open(os.path.join(D4, "b1_%s.json" % tag)))["mu"]); return r, mu
def mu_need(row, mu, lim=.05):
    s = np.array(row["scatter"]); 
    if s[0] <= lim: return 0.
    if s[-1] > lim: return np.inf
    i = int(np.argmax(s <= lim)); a, b = max(mu[i-1], .001), mu[i]; t = log(s[i-1]/lim)/log(s[i-1]/s[i]); return float(a*(b/a)**t)
class Need:
    """interpolation in ln m of the needed mass referred to today, max over fits of mu e^(1.5 dN) (H_0), since the epoch of the release differs between fits; vacuum scatter and shift, worst fit"""
    def __init__(s, tag="main", lim=.05, fits=None):
        r, mu = table(tag, fits); fs = sorted({x["fit"] for x in r}); ms = sorted({x["m"] for x in r}); ms = [m for m in ms if sum(x["m"] == m for x in r) == len(fs)]; s.lm = np.log(ms); G = lambda g: np.array([max(g(x) for x in r if x["m"] == m) for m in ms]); s.lim = lim
        s.mu0 = G(lambda x: mu_need(x, mu, lim)*exp(1.5*x["efolds_to_release"])); s.mu = G(lambda x: mu_need(x, mu, lim)); s.vac = G(lambda x: x["scatter"][0]); s.r = G(lambda x: x["r_shift"])
    def __call__(s, m):
        if np.interp(log(m), s.lm, np.log(s.vac)) <= log(s.lim): return 0.
        return float(exp(np.interp(log(m), s.lm, np.log(np.maximum(s.mu0, 1e-1)))))
def mu_of(m, al, M, U2, f, dN, mnu=None):
    """mass of delta from relic neutrinos at the release in H_0; M in GeV"""
    y2 = 8*pi*al/bet(M/(m*UNIT)); n = 112*HB3*exp(-3*dN); return np.sqrt(2*U2*y2/M**2*n*(mnu or MNU[f]))/(.68*H100)
def loop(m, al, M, mu=1.):
    """one-loop correction over m^2 chi_0^2/2, Dirac; constant and delta^2 parts removed at zero, quartic zero at mu m; units m=1"""
    mp = m*UPL; b = M/(m*UNIT); y2 = 8*pi*al/bet(b); x = y2*(.5/mp)**2; M2 = b*b; l = lambda z: np.log(z/mu**2); return -4/64/pi**2*((M2+x)**2*l(M2+x)-M2**2*l(M2)-x*(2*M2*l(M2)+M2))/((.5/mp)**2/2)
_A = {}
def al_loop(m, x, lim=.1):
    """largest alpha at M_N=x m; scales as m up to a logarithm"""
    k = (round(log(m)*2)/2, lim)
    if k not in _A:
        g = np.linspace(.002, .4999, 60); m0 = exp(k[0]); _A[k] = (g, np.array([brentq(lambda q: abs(loop(m0, 10**q, z*m0*UNIT))-lim, -30, -10) for z in g])-log(m0)/log(10))
    g, v = _A[k]; return 10**(np.interp(x, g, v))*m
def al_block(m, x):
    """Delta N = 0.1 from Pauli blocking. f0 = 24 pi^2 (Gamma/m)(H/m)(M_Pl/m)^2 /beta^2 * x_chi; own integration of the decay in units of Gamma, c=alpha M_Pl/m"""
    if "b" not in _A:
        def dN(c):
            def run(block):
                def f(n, y): rc = exp(-y[1]-3*n); r = y[0]*exp(-4*n); H = sqrt((rc+r)/3); f0 = 24*pi**2*c*c*H*rc/(rc+r)*1.; g = -math.expm1(-f0)/f0 if block and f0 > 1e-12 else 1.; return [g*rc*exp(4*n)/H, g/H]
                e = lambda n, y: y[1]-50
                e.terminal = True; return solve_ivp(f, (-8+0, 40), [1e-9, 0.], method="LSODA", rtol=1e-9, atol=1e-14, events=e).y[0, -1]
            return log(run(1)/run(0))/4
        _A["b"] = brentq(lambda c: dN(c)-.1, .005, 1.)
    return _A["b"]*bet(x)*m*UPL                                                   # c_eff = c/beta
OPT = dict(labf=1., wf=1., xmax=.45, dec=1., fac=1.5, sn=True, mnu=1., gmin=1., need=True, loop=.1, had=True)
def band(m, al, f, M, nd, o):
    mG = m*UNIT; g0 = GMIN*o["gmin"]*(max(1., L6.Ghad(mG)/GMIN) if o["had"] else 1.); g = al*mG/g0
    if g <= 1.005: return np.ones(len(M)), np.full(len(M), 1e-30)
    lo = np.exp(TB(np.full(len(M), min(log(g), L6.LOGG[-1])), np.log(np.clip(mG/2/M, L6.BO[0], L6.BO[-1])), grid=False))*g0/(L6.W(M, f)*o["wf"])*np.maximum(mG/2/M/L6.BO[-1], 1.); hi = lab(f, M)/o["labf"]; w = nd(m) if o["need"] else 0.
    if w > 0:
        lo = np.maximum(lo, (w/mu_of(m, al, M, 1., f, 0., MNU[f]*o["mnu"]))**2)
    return L6.usable(f, M, lo, np.maximum(hi, 1e-30), o["sn"])
def point(m, al, nd, o=OPT, flav=FL, n=140):
    """per flavour: factor in M_N, edges, U^2 at the best M, common decade"""
    mG = m*UNIT; out = {}
    for f in flav:
        if o["xmax"]*mG <= .12: out[f] = dict(factor=1.); continue
        M = np.geomspace(.1, o["xmax"]*mG, n); lo, hi = band(m, al, f, M, nd, o); w = np.log10(hi/lo); good = (w >= o["dec"]) & (al <= al_loop(m, M/mG, o["loop"])) & (al <= al_block(m, M/mG)); b = L6.interval(M, good); r = dict(factor=b[0], M=b[1:])
        if b[1]:
            i = int(np.argmax(np.where(good, w, -9))); r.update(best_M=M[i], best_U2=[lo[i], hi[i]]); c = 0.
            for k in range(len(M)):
                if M[k]*1.5 > b[2]*1.0001 or M[k] < b[1]*.9999: continue
                q = (M >= M[k]*.9999) & (M <= 1.5*M[k]*1.0001); c = max(c, log(hi[q].min()/lo[q].max())/log(10))
            r["common_decades"] = c
        out[f] = r
    return out
def ok(m, al, nd, o=OPT, flav=FL): return al < L6.a_T(m*UNIT) and any(p["factor"] >= o["fac"] for p in point(m, al, nd, o, flav).values())
def alpha_range(m, nd, o=OPT, flav=FL):
    A = np.geomspace(GMIN*o["gmin"]/(m*UNIT)*1.003, L6.a_T(m*UNIT), 45); g = [ok(m, a, nd, o, flav) for a in A]
    if not any(g): return None
    i, j = g.index(True), len(g)-1-g[::-1].index(True); e = []
    for a, b in ((i-1, i), (j+1, j)):
        if a < 0 or a >= len(A): e.append(float(A[b])); continue
        x, y = A[a], A[b]
        for _ in range(9): c = sqrt(x*y); x, y = (x, c) if ok(m, c, nd, o, flav) else (c, y)
        e.append(float(y))
    return e+[all(g[i:j+1])]
def m_edges(nd, o=OPT, flav=FL, lo=2e-15, hi=1.2e-12, mtop=None):
    """smallest and largest m with a non-empty range"""
    G = np.geomspace(lo, hi, 26); R = [alpha_range(m, nd, o, flav) for m in G]; return G, R
def best_rect(rows):
    """rows (m, lo, hi): largest square and, for each square, both widths"""
    b = (0., None)
    for i in range(len(rows)):
        for j in range(i+1, len(rows)):
            q = rows[i:j+1]
            if any(x[1] is None for x in q): continue
            w = log(q[-1][0]/q[0][0])/log(10); a, c = max(x[1] for x in q), min(x[2] for x in q); h = log(c/a)/log(10) if c > a else 0.
            if min(w, h) > b[0]: b = (min(w, h), dict(m=[q[0][0], q[-1][0]], alpha=[a, c], decades=[w, h]))
    return b
