"""Grid of clumps for d2_dirac: Gaussian clumps in amplitude and size, then random waves in an envelope."""
from d2_dirac import *
from multiprocessing import Pool
# larger cases of the first list (g0=1 and 0.1 with R=40, g0=3 with R>10, g0=10, random waves beyond L=30) were dropped: too slow; d2_large covers large clumps with y delta>m
G = [("gauss", g, R) for R in (5., 10., 20.) for g in (.1, .3, 1.)]+[("gauss", .02, 10.), ("gauss", 3., 5.), ("gauss", 3., 10.)]
H = [("random", .1, 15.), ("random", 1., 15.), ("random", .1, 30.), ("random", 1., 30.)]
def job(j):
    p, g, s = j; t = time.time(); d = ratio(g, s) if p == "gauss" else ratio(g, s, npt=6, prof="random", sv=.15, Lh=s, seed=2); d["prof"] = p; d["seconds"] = time.time()-t; return d
if __name__ == "__main__":
    f = os.path.join(HERE, "d2_dirac.json"); out = json.load(open(f)) if os.path.exists(f) else []; have = {(d["prof"], d["g0"], d.get("Lh", d["R"])) for d in out}; J = sorted([j for j in G+H if j not in have], key=lambda j: j[2]*max(1, j[1])**2*(2 if j[0] == "random" else 1))
    with Pool(2) as p:
        for d in p.imap(job, J): out.append(d); print({k: v for k, v in d.items() if k not in ("eps", "p2")}, flush=True); json.dump(out, open(os.path.join(HERE, "d2_dirac.json"), "w"), indent=0, default=float)
