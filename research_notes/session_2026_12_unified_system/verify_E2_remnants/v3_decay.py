"""Own decay law of dense clumps, own limits, edges of the violated and harmless part. Nothing imported from E2_remnants; its share table is read only for comparison.
Units: lengths in 1/m, g=y delta/m, rho=m^2 delta^2/2. Upper bound of the rate from counting states: at most one N per outgoing state. Narrow part: rate/Gamma <= 3 beta dE/(pi g^2 R) with dE/m the energy width of N, dE=beta-free sum 1.5 v (motion of chi, up to escape speed) + g (resonance width). Broad part: energy flux E^4/(8 pi^2) from N and Nbar up to E.
argv: share file (json with list 'bins'), tag"""
import os, sys, json, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); MP = 2.435e18; GS = 6.582e-25; BE = math.sqrt(.75)
S2 = json.load(open(os.path.join(HERE, "v2_scale.json"))); LX = np.log([p["m_GeV"] for p in S2])
def scale(m, fix):
    """H/m, R1 m, v1 at the collapse epoch. fix: put a=1 at rms 1.686 exactly (the D3 epoch is up to 0.25 e-folds later)"""
    f = lambda k: math.exp(np.polyval(np.polyfit(LX, np.log([p[k] for p in S2]), 2), math.log(m))); q = f("sigma_norm_factor") if fix else 1.; return f("H_first_over_m")*q**-1.5, f("R1_m")*q, f("v")*q**-.5
def gs(rho): return np.interp(np.log(rho), np.log([1e-5, 4e-4, 1e-3, .1, .15, .2, .5, 1, 5, 100, 1e3]), [3.36, 5., 10.6, 14., 25, 50, 65, 75, 86, 96, 106.75])
def Trh(m, a):
    T = 1e-2
    for _ in range(60): T = (90/math.pi**2/gs(T))**.25*math.sqrt(a*m*MP/3)
    return T
def rate(g, R, v, law):
    X = g*R*np.minimum(1, g/v); cap = np.maximum(1, np.sqrt(g)); br = np.where(g > 1, 11*g*g/R, 0.)
    if law == "slow": return 1/(1+X)
    if law == "E2fast": return np.minimum(cap, 4/(4+X)+br)
    if law == "vD3fast": return np.minimum(cap, 4/(4+X)+br+np.where(g > .3, .96*g*(1+np.log(1+R/np.sqrt(np.maximum(g, 1))))/R, 0.))
    if law == "own":                             # exact count, taken twice as a margin, smooth broad part from g=0.3
        n = 3*BE*(1.5*v+np.minimum(g, 1.))/(math.pi*g*g*R); e = np.where(g > .3, .5+1.5*g, 0.); b = 6/(math.pi*BE)*e**4/(g*g*R); return np.minimum(cap, 2*n/(2*n+1)+2*b)
    if law == "20x": return np.minimum(cap, 20*(4/(4+X)+br))          # no physics, only to see how far one can go
L_ = np.linspace(0, 14, 1200); Q_ = np.exp(-L_)
def left(m, a, rho, M, law, T, fix):
    H, R1, v1 = scale(m, fix); g = math.sqrt(8*math.pi*a/BE)*math.sqrt(2*178*3*rho)*H*MP/m; R = R1*(M/rho)**(1/3); v = v1*M**(1/3)*rho**(1/6); r = rate(g*Q_**2, R/Q_, v*Q_, law); t = np.concatenate([[0], np.cumsum((1/r[1:]+1/r[:-1])/2*np.diff(L_))])*GS/(a*m); return np.interp(np.log(T), np.log(t+1e-300), Q_, right=0.)
T_ = np.geomspace(.1, 1e6, 140); lg = lambda t, a, b: np.exp(np.interp(np.log(t), np.log(a), np.log(b)))
LT = [.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6]; LEP = [1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12]; HAD = [1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14]           # curves of verify_D3 (read by eye)
def Tg(t): return 1e-3*np.where(t < 3, .859, 1.149)/np.sqrt(t)             # t=2.42/sqrt(g) T^-2 s MeV^2, g=10.75 and 3.36
def Lany(t, late=.05, early=1., t0=1., wrongT=False):
    T = 1e-3*np.where(t < 3, .86, 1.32)/np.sqrt(t) if wrongT else Tg(t); w = np.where(t < t0, early, late)*.75*T; return np.where(t >= 1e4, np.minimum(w, 2*lg(t, LT, LEP)), w)
def pions(t):
    p = json.load(open(os.path.join(HERE, "v5_pions.json"))); return lg(t, p["t"], p["limit_per_entropy"])
def limit(kind, m, t, **k):
    if kind == "any": return Lany(t, **k)
    if kind == "pion": return np.minimum(Lany(t), pions(t)*m/(2*.45))
    if kind == "had": return np.minimum(Lany(t), lg(t, LT, HAD))
def ex_low(m, a, B, kind="any", law="E2fast", div=10., fix=False, tmin=.1, relax=False, **k):
    best = np.zeros(len(T_)); base = np.exp(-T_*a*m/GS)
    for g in set(b[3] for b in B):
        s = np.zeros(len(T_))
        for r, M, sh, gg in B:
            if gg != g or sh < 1e-5: continue
            q = sh*np.maximum(left(m, a, r, M, law, T_, fix)-base, 0)
            if relax: H, R1, v1 = scale(m, fix); R = R1*(M/r)**(1/3); v = v1*M**(1/3)*r**(1/6); q = np.where(T_ < .047*R/v*(R*v)**3/math.log(R*v)/m*GS, q, 0)
            s += q
        best = np.maximum(best, s)
    e = .75*Trh(m, a)*best/div/limit(kind, m, T_, **k); e[T_ < tmin] = 0; j = int(np.argmax(e)); return float(e[j]), float(T_[j])
def ex_high(m, a, law="slow", fix=False, kind="had", rare=1., slower=1.):
    """share 1 in every clump: densities from e^-3x to 1e5 rho_0, mass from the growth of the typical mass (n=1: M* ~ a^(3/2)) times 'rare'. slower: rate divided by this"""
    b = np.zeros(len(T_)); base = np.exp(-T_*a*m/GS); xd = 2/3*math.log(scale(m, fix)[0]/a)
    for x in np.arange(0, xd+.01, .5):
        for xi in (1., .1, .01, .001): b = np.maximum(b, np.maximum(left(m, a/slower, xi**-1.5*math.exp(-3*x), rare*math.exp(min(x, 2)*2.2+max(x-2, 0)*1.5)*xi**1.5, law, T_, fix)-base, 0)) if slower == 1 else np.maximum(b, np.maximum(left(m, a, xi**-1.5*math.exp(-3*x), rare*math.exp(min(x, 2)*2.2+max(x-2, 0)*1.5)*xi**1.5, law, T_/slower, fix)-base, 0))
    return float(np.max(.75*Trh(m, a)*b/limit(kind, m, T_)))
def edge(f, lo, hi, n=26):
    """largest m with f>1 on a log grid, then bisection; also the first gap below it"""
    g = np.geomspace(lo, hi, n); q = [f(x) > 1 for x in g]
    if not any(q): return None
    i = max(j for j in range(n) if q[j])
    if i == n-1: return float(hi)
    a, b = g[i], g[i+1]
    for _ in range(8): c = math.sqrt(a*b); a, b = (c, b) if f(c) > 1 else (a, c)
    return float(math.sqrt(a*b))
def whole(f, n=12):
    """largest m at which f(m, alpha)>1 for the whole alpha range of the region"""
    ok = None
    for m in np.geomspace(1.7, 150, 34):
        if all(f(m, a) > 1 for a in np.geomspace(4.77e-23/m, 1.9e-20*m/2, n)): ok = float(m)
        else: break
    return ok
AL = (2.5e-23, 1e-22, 6.5e-22, 3e-21, 1.7e-20)
if __name__ == "__main__":
    fn, tag = sys.argv[1], sys.argv[2]; B = [(math.exp(b["ln_rho"]), b["M"], b["share"], b["group"]) for b in json.load(open(fn))["bins"]]; o = {}
    VAR = {"as E2 (their T(t))": dict(wrongT=True), "as E2, right T(t)": {}, "epoch fixed": dict(fix=True), "law of verify_D3": dict(law="vD3fast"), "own bound": dict(law="own"), "20 times faster": dict(law="20x"), "10 percent": dict(late=.1), "30 percent": dict(late=.3), "100 percent": dict(late=1.), "only after 1 s": dict(tmin=1.), "only after 10 s": dict(tmin=10.), "own bound, fixed epoch, 30 percent, after 1 s": dict(law="own", fix=True, late=.3, tmin=1.), "share/30": dict(div=30.), "share/100": dict(div=100.), "not relaxed": dict(relax=True), "pion": dict(kind="pion"), "pion, own bound": dict(kind="pion", law="own"), "had": dict(kind="had")}
    for k, w in VAR.items(): o["violated: "+k] = dict(whole_range_up_to=whole(lambda m, a: ex_low(m, a, B, **w)[0]), edges={"%g" % a: edge(lambda m: ex_low(m, a, B, **w)[0], 2.2, 900) for a in AL}); print(tag, k, o["violated: "+k], flush=True)
    for k, w in {"slow, share 1": {}, "epoch fixed": dict(fix=True), "epoch fixed, masses x10": dict(fix=True, rare=10.), "epoch fixed, masses x10, rate/2": dict(fix=True, rare=10., slower=2.), "pion limit": dict(kind="pion")}.items(): o["harmless above: "+k] = {"%g" % a: edge(lambda m: ex_high(m, a, **w), 10, 6600, 30) for a in AL}; print(tag, "harmless above", k, o["harmless above: "+k], flush=True)
    o["points"] = [dict(m=m, alpha=a, T_rh=Trh(m, a), any=ex_low(m, a, B), any_own=ex_low(m, a, B, law="own"), pion=ex_low(m, a, B, kind="pion")) for m in (2, 7, 26, 60) for a in (2.5e-23, 6.5e-22, 1.7e-20)]
    for p in o["points"]: print(p)
    json.dump(o, open(os.path.join(HERE, "v3_edges_%s.json" % tag), "w"), indent=0)
