"""Shift of the global decay time and late energy of remnants on the map. Status rules: declared.json.
violated (remnants): simulated share (E2 s2_shares.json, group = one density cut)/10, fastest escape of the project, limit for any N (own p1_bbn.json at 0.03-10 s, weakest split; after 1e4 s the electromagnetic curve). harmless: matter ever in a halo (mu, nu), share erfc(nu/sqrt2) xi^1.5 inside xi R, slow escape, strongest limit; times 3."""
from p0_lib import *
B = [(math.exp(b["ln_rho"]), b["M"], b["share"], b["group"]) for b in json.load(open(os.path.join(BASE, "E2_remnants", "s2_shares.json")))["bins"] if b["share"] > 1e-4]
P1 = json.load(open(os.path.join(OUT, "p1_bbn.json")))["rows"]; _t = np.array([r["tau_s"] for r in P1]); _r = np.array([r["weakest_limit_in_units_of_radiation"] for r in P1])
LT = np.array([.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6]); LEP = np.array([1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12]); HAD = np.array([1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14])          # arXiv:1709.01211 figures 12, 13, read by eye in verify_D3
lg = lambda t, a, b: np.exp(np.interp(np.log(t), np.log(a), np.log(b))); PI = json.load(open(os.path.join(BASE, "verify_E2_remnants", "v5_pions.json")))
Tg = lambda t: 1e-3*np.where(t < 3, .859, 1.149)/np.sqrt(t); TS = np.geomspace(.03, 1e6, 130)
def L_any(t, kind="own"):
    r = lg(t, _t, _r) if kind == "own" else np.where(t < 1, 1., .05); r = np.where(t < .1, 1e9, r) if kind == "E2" else r; w = r*.75*Tg(t); return np.where(t >= 1e4, np.minimum(w, 2*lg(t, LT, LEP)), w)
def L_strong(m, t):
    b = np.minimum(np.where(t < .1, 1e9, np.where(t < 1, 1., .05))*.75*Tg(t), 1e9); p = np.where(t < .1, 1e9, lg(t, PI["t"], PI["limit_per_entropy"])*m/(2*.45)); b = np.minimum(b, p); return np.minimum(b, np.where(t < .1, 1e9, lg(t, LT, HAD))) if m > 4.2 else b
def shift(al, m, h, prof, f, law):
    """relative delay of the half-energy time: share f of the matter in halos formed at H=h Gamma"""
    H = h*al; g = g_of(al, m, H); X = g*g/(H*math.sqrt(89.))                    # g^2 R/v, R/v = 1/(H sqrt(89))
    if prof: c = float(prof); u = lambda z: np.log(1+z)-z/(1+z); r = np.geomspace(1e-3, 1, 80); M = u(c*r)/u(c); w = np.diff(M); q = np.sqrt(r[1:]*r[:-1]); rho = c**3/3/u(c)/(c*q*(1+c*q)**2); X = X*rho*q/np.sqrt(u(c*q)/u(c)/q); w = np.append(w, M[0]); X = np.append(X, X[0])
    else: w, X = np.array([1.]), np.array([X])
    e = 1/(1+X) if law == "slow" else 4/(4+X); lo, hi = 0., 1e9
    for _ in range(90): t = (lo+hi)/2; E = f*np.sum(w*np.exp(-t*e))+(1-f)*math.exp(-t); lo, hi = (t, hi) if E > .5 else (lo, t)
    return lo/math.log(2)-1
def low_x(h, m, al, law=fast, kind="own", div=10., res=False):
    base = np.exp(-TS*al*m/GEVS); best = np.zeros(len(TS)); H1 = h.H1
    for G in set(b[3] for b in B):
        s = np.zeros(len(TS))
        for r, M, sh, gg in B:
            if gg == G: g = g_of(al, m, H1)*math.sqrt(r); R0, v0 = h.size(h.mu1, H1); s += sh*np.maximum(left(m, al, g, R0*(M/r)**(1/3), v0*M**(1/3)*r**(1/6), law, TS)-base, 0)
        best = np.maximum(best, s)
    e = .75*T_dec(m, al)*best/div; q = e/(L_strong(m, TS) if kind == "strong" else L_any(TS, kind)); j = int(np.argmax(q)); return float(q[j]), float(TS[j])
XI = np.array([1., .3, .1, .03, .01, .003, .001])
def high_x(h, m, al, law=slow, kind="strong", nus=(.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6., 7.), detail=False):
    base = np.exp(-TS*al*m/GEVS); best = (0., None); L = L_strong(m, TS) if kind == "strong" else L_any(TS, kind); E = .75*T_dec(m, al)
    for x in np.arange(-2., 26., 1.):
        for nu in nus:
            H = h.Hc(x, nu)
            if H < al or H > 1e-3*h.H1*1e6: continue
            mu = h.mu1*math.exp(x); R, v = h.size(mu, H); g = g_of(al, m, H)
            for xi in XI:
                sh = 3*float(erfc(nu/math.sqrt(2)))*xi**1.5
                if E*min(sh, 1.) < 1e-14: continue
                q = min(sh, 1.)*np.maximum(left(m, al, g*xi**-.75, xi*R, v*xi**.25, law, TS)-base, 0)*E/L; j = int(np.argmax(q))
                if q[j] > best[0]: best = (float(q[j]), dict(t=float(TS[j]), ln_mass=float(x), nu=nu, xi=float(xi)))
    # stars in the halos: 5 percent of the matter in stars up to the critical mass (same assumption as E2), slow law with half of the surface term of D3
    for lam in np.geomspace(.003, MUC/2.062, 12): g, R = y_of(al)*2*lam**2*MP/m, 1.83/lam; st = lambda G, r, v: np.minimum(np.maximum(1., np.sqrt(G)), 1/(1+G*r)+np.where(G > .3, .16*G*(1+np.log(1+r/np.sqrt(np.maximum(G, 1))))/r, 0.)); q = .05*np.maximum(left(m, al, g, R, 1., st, TS)-base, 0)*E/L; j = int(np.argmax(q)); best = (float(q[j]), dict(t=float(TS[j]), star=lam*2.062/MUC)) if q[j] > best[0] else best
    return best
def edge(f, a, b, n=24):
    """crossing of f=1 in alpha between a and b: list of intervals where f>1"""
    g = np.geomspace(a, b, n); q = [f(z) > 1 for z in g]; out = []; i = 0
    def bis(p, r):                                                            # f(p)>1, f(r)<=1
        for _ in range(9): c = math.sqrt(p*r); p, r = (c, r) if f(c) > 1 else (p, c)
        return math.sqrt(p*r)
    while i < n:
        if q[i]:
            j = i
            while j+1 < n and q[j+1]: j += 1
            out.append([a if i == 0 else bis(g[i], g[i-1]), b if j == n-1 else bis(g[j], g[j+1])]); i = j+1
        else: i += 1
    return out
def medge(f, a, b, n=26):
    g = np.geomspace(a, b, n); q = [f(z) > 1 for z in g]
    if not any(q): return None
    i = max(k for k in range(n) if q[k])
    if i == n-1: return float(b)
    p, r = g[i], g[i+1]
    for _ in range(8): c = math.sqrt(p*r); p, r = (c, r) if f(c) > 1 else (p, c)
    return float(math.sqrt(p*r))
if __name__ == "__main__":
    o = {}; AL = (2.5e-23, 1e-22, 6.5e-22, 3e-21, 1.7e-20); H = lambda m: Halo(m); f3 = lambda x: x and float("%.3g" % x)
    o["edges in m (GeV) at fixed alpha"] = E = {}
    for k, fn in {"violated, own limit": lambda m, a: low_x(H(m), m, a)[0], "violated, limit of E2": lambda m, a: low_x(H(m), m, a, kind="E2")[0], "violated, strongest class of N": lambda m, a: low_x(H(m), m, a, kind="strong")[0], "not harmless, slow, mass function": lambda m, a: high_x(H(m), m, a)[0], "same, fast escape": lambda m, a: high_x(H(m), m, a, law=fast)[0]}.items(): E[k] = {"%g" % a: f3(medge(lambda m: fn(m, a), 2., 6500.)) for a in AL}; print(k, E[k], flush=True)
    o["delay 10 percent: alpha M_Pl/m"] = D = {}
    for k, (h, p, f, l) in {"smallest estimate": (.67, 0, .9, "fast"), "uniform, H=Gamma": (1., 0, 1., "slow"), "largest estimate": (2.7, 10, 1., "slow")}.items():
        lo, hi = 1e-5, 10.
        for _ in range(50): c = math.sqrt(lo*hi); lo, hi = (lo, c) if shift(c*2/MP, 2., h, p, f, l) > .1 else (c, hi)
        D[k] = lo; print(k, "c=%.3g, alpha at 2 GeV %.3g" % (lo, lo*2/MP))
    json.dump(o, open(os.path.join(OUT, "p3_edges.json"), "w"), indent=0)
