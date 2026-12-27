"""V5. Own map and rectangles."""
from vstar import *
import multiprocessing as mp
REG = json.load(open(os.path.join(BASE, "E4_closure", "p2_region.json")))["rows"]; _m = np.log([r["m_GeV"] for r in REG]); alo = lambda m: float(np.exp(np.interp(math.log(m), _m, np.log([r["alpha"][0] for r in REG])))); ahi = lambda m: min(1.9e-20*m/2, float(np.exp(np.interp(math.log(m), _m, np.log([r["alpha"][1] for r in REG])))))
MS = np.geomspace(1.7, 6500, 40); AG = 10**np.arange(-25.08, -16.1, .08)
def cell(a):
    m, al = a; h = H(m); T = Tdec(m, al); LL = float(share_limit(grams(MUC, m), T, False)[0]); o = dict(m=m, a=al, dl=delay(al, m, .67, .9, quick), dm=delay(al, m, 1., 1., slow), dh=delay(al, m, 2.7, 1., slow, 10.), ll=min(low(h, al)[0], low(h, al, "verify_E2")[0]), lt=max(low(h, al, r, div=1., loss=.27)[0] for r in RUNS), l0=low(h, al, L=LSTAR)[0], lh=max(high(h, al), stars_late(h, al, 1.)))
    o["su"] = iso_excess(h, al); o["sd"] = iso_excess(h, al, q=.19); o["scap"] = iso_excess(h, al, cap=True); o["scapd"] = iso_excess(h, al, cap=True, q=.3, grow=False, strict=False)
    o["mc"] = merged(h, al)/LL; o["mb"] = merged(h, al, fr=1/12)/LL; o["mn"] = merged(h, al, base=1., loss=0., timing=False, b=.03)/LL; o["mhard"] = merged(h, al, q=1., loss=.6)/LL; o["dir"] = direct(h, al); return o
LSTAR = Lweak("E2")
def rectangles(G, lm, la):
    """largest by the shorter side, then by area; sides are distances between grid points"""
    best = (-1., -1., None)
    for i in range(len(lm)):
        for j in range(i, len(lm)):
            c = np.append(G[i:j+1].all(0), False); k = None
            if not c.any(): break
            for n, z in enumerate(c):
                if z and k is None: k = n
                if not z and k is not None:
                    w, t = lm[j]-lm[i], la[n-1]-la[k]; key = (min(w, t), w*t)
                    if key > best[:2]: best = key+(dict(m=[10**lm[i], 10**lm[j]], alpha=[10**la[k], 10**la[n-1]], decades=[w, t]),)
                    k = None
    return best[2]
r3 = lambda v: {a: r3(b) for a, b in v.items()} if isinstance(v, dict) else [r3(b) for b in v] if isinstance(v, (list, tuple)) else float("%.3g" % v) if isinstance(v, (float, np.floating)) else v
if __name__ == "__main__":
    J = [(float(m), float(a)) for m in MS for a in AG if alo(m) <= a <= ahi(m)]; print(len(J), flush=True)
    with mp.get_context("fork").Pool(2) as p: O = p.map(cell, J, chunksize=8)
    pickle.dump((MS, AG, O), open(os.path.join(SC, "work_verify_e_close", "map.pkl"), "wb")); print("done")
