from chain import *
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    o = {"Gamma_min_GeV": GMIN, "reference_ratio": dict(zip((TG*1e3).tolist(), ref()))}; r = run(GMIN, 1., 1., inst=True)
    q = r[:, 2]/r[:, 4]; i = int(np.argmin(abs(np.log(q)))); o["T_MeV_at_equality_reference"] = r[i, 1]*1e3; print(o)
    a = run(GMIN, 1., 1., inst=True, h=.005); o["step_check"] = [float(ratio(a, T)/ratio(r, T)) for T in TG]; b = run(3*GMIN, 1e5*GMIN, 3.); c = run(3*GMIN, 1., 1., inst=True); o["fast_N_equals_instant"] = [float(ratio(b, T)/ratio(c, T)) for T in TG[:3]]; print(o["step_check"], o["fast_N_equals_instant"])
    rows = []; t = time.time()
    for bo in (1.1111, 1.6667, 3., 10.):
        for g in (1.02, 1.1, 1.3, 2., 5., 30., 1e3): rows.append(dict(boost=bo, Gx_over_min=g, GN_min_over_Gmin=GN_min(g*GMIN, bo))); print(rows[-1], round(time.time()-t), flush=True)
    o["table"] = rows; json.dump(o, open(os.path.join(HERE, "l3_chain.json"), "w"), indent=0, default=float)
