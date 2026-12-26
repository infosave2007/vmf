"""Own quanta: charge of chi for several C and shapes of F, gravitons; one solved cycle gives the bounce (main fit, m=7e-14)."""
from own import *
import pickle
from multiprocessing import Pool
KS = 10.**np.arange(-2.6, 1.3001, .1)
def job(a):
    lab, C, kw, tens = a; J = pickle.load(open(WORK+"/ref.pkl", "rb"))
    try: n = quanta(J, C, KS, tensor=tens, **kw)
    except Exception as e: return lab, C, repr(e)[:120], None
    return lab, C, charge(KS, n), charge(KS[KS < 10], n[KS < 10])
if __name__ == "__main__":
    J = Joint("pd_dovekie_d1", 7e-14, 9.3e-25, lambda C: .0684, .01544); J.ext = None; pickle.dump(J, open(WORK+"/ref.pkl", "wb"))
    A = [("graviton", 1., {}, True), ("graviton depth 400", 1., dict(dep=400.), True)]+[("main", c, {}, False) for c in (120., 150., 185., 230., 249.)]+[("main depth 400", 185., dict(dep=400.), False)]
    for nm, kw in (("edge 1", dict(edge=1.)), ("edge 1.5", dict(edge=1.5)), ("C step 3", dict(cst=(0., 3.))), ("C step 5", dict(cst=(0., 5.))), ("C step 8", dict(cst=(0., 8.))), ("C step septic 4", dict(ckind="septic"))): A += [(nm, c, kw, False) for c in (150., 185.)]
    out = []
    with Pool(2) as p:
        for r in p.imap(job, A): out.append(r); print(r, flush=True); json.dump(out, open("u1_quanta.json", "w"), indent=0)
