"""Charges of the chi quanta and gravitons: own track, own solver."""
from bq import *
from multiprocessing import Pool
SH = {"V7 edge st4 scaled": dict(edge=0., scaled=1), "main": {}, "edge1": dict(edge=1.), "w2": dict(st=(0., 2.)), "w3": dict(st=(0., 3.)), "w6": dict(st=(0., 6.)), "w8": dict(st=(0., 8.)), "cubic4": dict(kind=Q3), "lnF4": dict(mode="lnF"), "lnF8": dict(mode="lnF", st=(0., 8.)), "2to6": dict(st=(2., 6.))}
def job(a):
    lab, C, P, D, ks = a; T = Track(P); kw = dict(SH[lab]) if lab != "graviton" else {}
    if kw.pop("scaled", 0): kw["st"] = (0., 4*P/40)
    lf = T.lnF(C=C, **kw) if lab != "graviton" else np.zeros((2, len(T.d)))
    n = modes(T, lf, ks, D); d = ks**4*n; return lab, C, P, D, float(ks[0]), float(ks[-1]), charge(n, ks), float(d[0]/d.max()), float(d[-1]/d.max()), float(ks[d.argmax()]), charge(n[ks < 7.95], ks[ks < 7.95]), T.phase, T.err
if __name__ == "__main__":
    for x in (1.5, 2., 5., 50.): T = Track(43.6, v0=x*.5*math.exp(-550*(43.6/40)**2*math.sin(math.pi*6.3/40)**2)); print("attractor: v0/sqrt|V|", x, "phase", T.phase, flush=True)
    J = [("graviton", 1., 43.6, 100., KS), ("graviton", 1., 43.6, 300., KS), ("graviton", 1., 43.6, 1000., KS), ("main", 249., 43.6, 100., KS), ("main", 249., 43.6, 300., KS), ("main", 249., 43.6, 100., 10.**np.arange(-3.8, 1.8, .05)), ("main", 187., 49.5, 100., KS), ("main", 1., 43.6, 100., KS)]
    J += [(l, 249., 43.6, 100., KS) for l in SH if l != "main"]+[("V7 edge st4 scaled", 249., 40., 100., KS), ("V7 edge st4 scaled", 1., 43.6, 100., KS)]
    J += [("main", c, 48.5, 100., KS) for c in (140., 160., 210., 249.)]
    out = []
    with Pool(2) as p:
        for r in p.imap(job, J): out.append(r); print(r, flush=True); json.dump(out, open("v1_quanta.json", "w"), indent=0)
