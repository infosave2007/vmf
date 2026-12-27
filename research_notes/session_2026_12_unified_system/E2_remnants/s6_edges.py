"""Edges in alpha at fixed m, by bisection in ln alpha, for several variants. Shares: s2_shares.json. waves: expansion of relaxed remnants with zeta (s5_wave.py), alternative cuts taken separately as in s4_map."""
from s4_map import *
from s5_wave import left_w
TW = np.geomspace(.1, 1e5, 28); ALT = {}
def low_w(m, al, zeta, extra=()):
    best = np.zeros(len(TW)); B = BINS+list(extra)
    for g in sorted(set(b[3] for b in B)):
        s = np.zeros(len(TW))
        for r, M, sh, gg in B:
            if gg == g and sh > 1e-3: s += sh*np.maximum(left_w(m, al, r, M, "fast", TW, zeta)-np.exp(-TW*al*m/GEVS), 0.)
        best = np.maximum(best, s)
    e = .75*T_rh(m, al)*best; return {k: float(np.max(e/v)) for k, v in lims(m, TW).items()}
def scan(f, m, n=22):
    """alpha interval(s) where f>1"""
    lo, hi = region(m); g = np.geomspace(lo, hi, n); q = [f(m, a) > 1 for a in g]
    if not any(q): return None
    i = max(j for j in range(n) if q[j]); j0 = min(j for j in range(n) if q[j]); r = [None, None]
    def bis(a, b):                                    # f(a)>1, f(b)<1
        for _ in range(9): c = math.sqrt(a*b); a, b = (c, b) if f(m, c) > 1 else (a, c)
        return math.sqrt(a*b)
    return dict(alpha_from=float(lo if j0 == 0 else bis(g[j0], g[j0-1])), alpha_to=float(hi if i == n-1 else bis(g[i], g[i+1])), whole_range=bool(all(q)), holes=bool(not all(q[j0:i+1])), region=[lo, hi])
st = lambda m: "nucleon" if m > 4.2 else "pion"
_t = json.load(open(os.path.join(HERE, "s2_tree.json"))); _g = lambda g: {"-3": 1, "-6": 2}.get(g, 0)
def tree(g, x): q = _t["point 1 from 2 gen %d harsh" % _g(g)]["at"]; k = sorted(map(float, q)); return float(np.interp(x, k, [q["%g" % z] for z in k]))
PT_ = .39                                           # steepest decline of the simulated share per e-fold (r128, last half e-fold), applied to every generation
def trend(g, x): return math.exp(-PT_*max(x-2., 0.))
V = {"violated: harsh tree, any N": lambda m, a: excess_low(m, a, fac=tree)["any"], "violated: harsh tree, strongest": lambda m, a: excess_low(m, a, fac=tree)[st(m)], "violated: trend, any N": lambda m, a: excess_low(m, a, fac=trend)["any"], "violated: trend, pions": lambda m, a: excess_low(m, a, fac=trend)["pion"], "violated: trend, strongest": lambda m, a: excess_low(m, a, fac=trend)[st(m)],
     "violated: share/10, any N": lambda m, a: excess_low(m, a)["any"]/10, "violated: share/100, any N": lambda m, a: excess_low(m, a)["any"]/100, "violated: share/10, pions": lambda m, a: excess_low(m, a)["pion"]/10, "violated: share/10, strongest": lambda m, a: excess_low(m, a)[st(m)]/10,
     "violated: share/10, any N, waves zeta=1": lambda m, a: low_w(m, a, 1., X9())["any"]/10, "violated: share/10, any N, waves zeta=0.1": lambda m, a: low_w(m, a, .1, X9())["any"]/10, "violated: share/10, strongest, waves zeta=1": lambda m, a: low_w(m, a, 1., X9())[st(m)]/10,
     "not harmless": lambda m, a: excess_high(m, a)[st(m)], "not harmless, any share": lambda m, a: excess_high(m, a, share=1)[st(m)], "not harmless, with stars": lambda m, a: max(excess_high(m, a)[st(m)], star_high(m, a)[st(m)])}
_f = os.path.join(HERE, "s2_shares_big.json")
_X = [(math.exp(b["ln_rho"]), b["M"], b["share"], "big "+b["group"]) for b in json.load(open(_f))["bins"]]
X9 = lambda: _X
MS = [1.64, 2, 3.5, 5, 7, 10, 14, 20, 26, 35, 45, 60, 80, 100, 127, 160, 200, 260, 330, 420, 600, 1000, 2000, 4000, 6600]
def job(a): return a, scan(V[a[0]], a[1], 14 if "waves" in a[0] else 22)
if __name__ == "__main__":
    from multiprocessing import Pool
    o = {k: {} for k in V}; J = [(k, m) for k in V for m in MS if not (k.startswith("violated") and m > 700)]
    with Pool(int(os.environ.get("NP", "1"))) as p:
        for (k, m), r in p.imap(job, J): o[k]["%g" % m] = r; print(k, m, None if r is None else ("%.2g..%.2g" % (r["alpha_from"], r["alpha_to"]), "ALL" if r["whole_range"] else "", "holes" if r["holes"] else ""), flush=True)
    json.dump(dict(shares=SH["source"], edges=o), open(os.path.join(HERE, "s6_edges.json"), "w"), indent=0)
