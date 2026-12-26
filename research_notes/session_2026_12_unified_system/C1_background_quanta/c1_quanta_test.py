"""Controls of the vectorised mode solver: gravitons, V7, old variant C, step halving, start depth, dependence on P."""
from cbg import *
import time
out = {}
def run(P):
    return reference_track(P, **SHAPES["V7 edge, step 4 scaled with P (old variant C)"])
if __name__ == "__main__":
    U, I, o, tr = run(43.6); t = time.time()
    n1 = numbers(U, tr, KS, [(0., 1.)], tensor=True); q1, d = charge(n1[0]); out["q1_tensor_one_polarisation"] = q1; print("tensor q1", q1, "old 0.015440", time.time()-t, flush=True)
    cs = [(.0104, 1.), (.0104, 249.), (.0104, 7012.)]; base = numbers(U, tr, KS, cs); print("time", time.time()-t)
    for lab, kw in (("base", {}), ("step/2", dict(res=.02)), ("depth 300", dict(D=300.)), ("late 100", dict(late=100.))):
        n = numbers(U, tr, KS, cs, **kw) if kw else base; q = [charge(z)[0] for z in n]
        out[lab] = q; print(lab, q, "max rel change of n, k<8", float(np.max(np.abs(n/base-1)[:, KS < 8])), time.time()-t, flush=True)
    out["old_code_V7edge"] = {"C=1": 1.02230, "C=249": 1.97423, "C=7012": 30.4398, "note": "v6_quanta.json, track P=40, k up to 7.9"}
    for P in (40., 50.):
        U, I, o, tr = run(P); out[f"P={P}"] = [charge(z)[0] for z in numbers(U, tr, KS, cs)]; print("P", P, out[f"P={P}"], [charge(z[KS < 7.95], KS[KS < 7.95])[0] for z in numbers(U, tr, KS, cs)], flush=True)
    json.dump(out, open(HERE/"c1_quanta_test.json", "w"), indent=1)
