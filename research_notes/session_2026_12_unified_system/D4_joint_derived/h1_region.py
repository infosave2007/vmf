"""Items (1)-(10) on (m, alpha): edges, largest rectangles, variants, one fixed pair (M_N, U^2). Reads b1_*.json, b2_penalty.json, g2_*.json."""
from c1_map import *
from g1_clumps import c10, pions
from scipy.interpolate import RegularGridInterpolator
import glob
PEN = json.load(open(os.path.join(D4, "b2_penalty.json")))
def merge(tags, out="b1_all.json"):
    rows = []; mu = None
    for t in tags: d = json.load(open(os.path.join(D4, "b1_%s.json" % t))); mu = d["mu"]; rows += [r for r in d["rows"] if "fail" not in r]
    save(out, dict(mu=mu, rows=rows))
def r_limit(lim=2., fsky=.86, scale=1.): return min(float(np.interp(lim/scale, [fsky*x for x in v], PEN["r"])) for v in PEN["fsky1"].values())
def m_pen(nd, lim=2., fsky=.86, scale=1.): r = r_limit(lim, fsky, scale); return float(exp(np.interp(log(r), np.log(nd.r), nd.lm))) if nd.r[-1] > r else None
GP = {(f, M): pions(M, f)/M for f in FL for M in (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.1, 1.5, 1.8)}
def pg(f, M): q = sorted(k[1] for k in GP if k[0] == f); return np.exp(np.interp(np.log(M), np.log(q), np.log([max(GP[f, z], 1e-6) for z in q])))
L2 = json.load(open(os.path.join(D4, "g2_late.json"))); LW = json.load(open(os.path.join(D4, "g2_worst.json"))); _F = np.array([[[max(x, 1e-9) for x in c[0]] if c else [1e6]*7 for c in r] for r in L2["excess_fast_slow"]]); FAST = RegularGridInterpolator((np.log(L2["m_GeV"]), np.log(L2["c"]), np.log(L2["gamma"])), np.log(_F), bounds_error=False, fill_value=None)
_w = np.array([[max(c, 1e-9) if c is not None else 1e9 for c in r] for r in LW["excess_no_survival_assumption"]]); WORST = RegularGridInterpolator((np.log(LW["m_GeV"]), np.log(LW["c"])), np.log(_w), bounds_error=False, fill_value=None)
XG = np.linspace(.01, .49, 13); C10 = {h: np.array([c10(x, h) for x in XG]) for h in (.67, 1., 2.7)}
def mask(m, al, f, M, o):
    """item (10): True where it is not violated"""
    if not o.get("clump"): return np.ones(len(M), bool)
    mG = m*UNIT; c = al/(m*UPL); a = c <= np.interp(M/mG, XG, C10[o.get("h", 1.)])
    if o["clump"] == "half": return a
    if o["clump"] == "clean": return a & (WORST([[log(mG), log(c)]])[0] <= 0)
    e = np.exp(FAST(np.array([[log(mG), log(c), log(g)] for g in np.clip(pg(f, np.minimum(M, 1.8)), 1e-6, 1.)]))); return a & (.01*e <= 10)
def point2(m, al, nd, o, flav=FL, n=110):
    mG = m*UNIT; best = (1., None); 
    for f in flav:
        if o["xmax"]*mG <= .12: continue
        M = np.geomspace(.1, o["xmax"]*mG, n); lo, hi = band(m, al, f, M, nd, o); w = np.log10(hi/lo); g = (w >= o["dec"]) & (al <= al_loop(m, M/mG, o["loop"])) & (al <= al_block(m, M/mG)) & mask(m, al, f, M, o); b = L6.interval(M, g)
        if b[0] > best[0]: best = (b[0], (f, b[1], b[2], float(w[g].max())))
    return best
def ok2(m, al, nd, o, flav=FL): return al < L6.a_T(m*UNIT) and point2(m, al, nd, o, flav)[0] >= o["fac"]
def grid(nd, o=OPT, flav=FL, m=np.geomspace(2.5e-15, 4.4e-11, 68), na=70):
    A = np.geomspace(3e-26, 2e-16, na*2); return m, A, np.array([[al*mm*UNIT > GMIN*o["gmin"] and ok2(mm, al, nd, o, flav) for al in A] for mm in m])
def edge_m(nd, o, al, a, b, flav=FL):
    """bisection in m between failing a and passing b"""
    for _ in range(14): c = sqrt(a*b); a, b = (a, c) if ok2(c, al, nd, o, flav) else (c, b)
    return b
def rect(m, A, G, mtop):
    """largest square of passing cells, decades; and widest alpha for the full m range"""
    I = [i for i in range(len(m)) if m[i] <= mtop*1.0001]; best = (0., None); lm, la = np.log10(m), np.log10(A); area = (0., None)
    for i in I:
        run = np.ones(len(A), bool)
        for j in range(i, I[-1]+1):
            run = run & G[j]
            if not run.any(): break
            k = 0
            while k < len(A):
                if run[k]:
                    e = k
                    while e+1 < len(A) and run[e+1]: e += 1
                    w, h = lm[j]-lm[i], la[e]-la[k]; s = min(w, h); d = dict(m=[m[i], m[j]], m_GeV=[m[i]*UNIT, m[j]*UNIT], alpha=[A[k], A[e]], decades=[w, h])
                    if s > best[0]+1e-9: best = (s, d)
                    if min(w, 1e9) >= 1 and h >= 1 and w*h > area[0]: area = (w*h, d)
                    k = e+1
                else: k += 1
    return dict(square=best[0], **(best[1] or {}), largest_area=area[1])
