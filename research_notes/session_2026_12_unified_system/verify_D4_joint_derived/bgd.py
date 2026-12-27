"""Background for the check: second engine of the project (C4 jlib with cfit and vbg), charge of the phi quanta 1.22 added. Saves the track from the release of chi to the next bounce as arrays. argv: fits m:alpha,..."""
import os, sys, json, math, pickle
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); CACHE = os.path.join(os.environ["UNI_SCRATCH"], "work_verify_d_joint"); os.makedirs(CACHE, exist_ok=True)
import numpy as np
def make(m, al, fit, q=1.22):
    fn = os.path.join(CACHE, "bg_%.4g_%.4g_%s_%g.pkl" % (m, al, fit, q))
    if os.path.exists(fn): return pickle.load(open(fn, "rb"))
    sys.path.insert(0, os.path.join(ROOT, "C4_joint_point")); import jlib; vn = jlib.vn; f = jlib.q_of_C(jlib.MAIN); old = jlib.q_of_C; jlib.q_of_C = lambda lab: (lambda C: f(C)+q)
    try: U, I, o, r = jlib.bg(m, al, fit=fit)
    finally: jlib.q_of_C = old
    ch = jlib.cfit.chain(U, I); rel = vn.release(U, I); a = vn.After(U, I, rel, r["delta"]); p = np.concatenate([np.linspace(rel["p"], rel["p"]+.6, 1500), np.linspace(rel["p"]+.6, a.pe, 4500)[1:]]); Y = np.array([a.sol.sol(x) for x in p]); L = np.array([U.lnF(x, r["delta"]) for x in p])
    d = dict(m=m, alpha=al, fit=fit, h=float(I["h"]), H0=float(I["H0"]), p=p, v=np.exp(Y[:, 0])/I["H0"], H=Y[:, 1], n=Y[:, 2]-a.n, lF=L[:, 0], lFp=L[:, 1], dN=float(rel["n"]-I["N0"]), Wphi=float(U.off[1]-U.off[0]), hb=float(a.hb), k2=float(a.k2()/a.H0), r={k: float(v) for k, v in r.items() if isinstance(v, (float, np.floating))}, chain=ch)
    pickle.dump(d, open(fn, "wb")); return d
def job(a):
    try: d = make(*a); return a, d["r"]["P"], d["r"]["r_shift"], d["r"]["fNL"]
    except Exception as e: return a, type(e).__name__+" "+str(e)[:100]
if __name__ == "__main__":
    from multiprocessing import Pool
    FI = json.load(open(os.path.join(ROOT, "D4_joint_derived", "b2_penalty.json")))["fsky1"]; F = sorted(FI) if sys.argv[1] == "all" else sys.argv[1].split(",")
    with Pool(2) as p:
        for z in p.imap(job, [(*map(float, x.split(":")), f) for x in sys.argv[2].split(",") for f in F]): print(z, flush=True)
