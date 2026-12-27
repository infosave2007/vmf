"""Ten fits at corners and centre: penalty, needed U^2, all items; second engine; summary.json."""
from h1_region import *
nd = Need("all"); rows = []; RG = PEN["r"]; E = [r for t in ("corners", "clean") if os.path.exists(os.path.join(D4, "e1_%s.json" % t)) for r in json.load(open(os.path.join(D4, "e1_%s.json" % t)))]; out = {"points": []}
for m, al in sorted({(r["m"], r["alpha"]) for r in E}):
    q = [r for r in E if (r["m"], r["alpha"]) == (m, al) and "fail" not in r]; mG = m*UNIT; M = np.array([.7 if mG < 3 else 1.5]); s = []
    lo, hi = band(m, al, "tau", M, nd, OPT); Um = sqrt(lo[0]*hi[0]); w = []
    for r in q:
        mu = float(mu_of(m, al, M[0], lo[0], "tau", r["efolds_to_release"])); x = np.log([.03]+r["mu"][1:]); y = np.log(r["scatter"]); sc = float(exp(np.interp(log(max(mu, .03)), x, y))) if mu < 1 else r["scatter"][-1]; w.append((sc, r["fit"], mu)); s.append((.86*float(np.interp(r["r_shift"], RG, PEN["fsky1"][r["fit"]])), r["fit"]))
    out["points"].append(dict(m=m, m_GeV=mG, alpha=al, fits=len(q), T_dec_GeV=q[0]["T_dec_GeV"], M_N=M[0], U2_tau=[lo[0], hi[0]], worst_penalty=max(s), worst_vacuum_scatter=max((r["scatter"][0], r["fit"]) for r in q), worst_scatter_at_smallest_U2=max(w), fNL=[min(r["fNL"] for r in q), max(r["fNL"] for r in q)], S=max(abs(r["S"]) for r in q), dNeff=max(r["dNeff_quanta"] for r in q), cycles=min(r["cycles"] for r in q), phase=max(r["phase_scatter"] for r in q), P=q[0]["P"], loop=float(loop(m, al, M[0])), item10={k: ok2(m, al, nd, {**OPT, "clump": k}) for k in ("half", "late", "clean")})); print(slim(out["points"][-1]))
if os.path.exists(os.path.join(D4, "e2_second.json")):
    out["second_engine"] = []
    for d in json.load(open(os.path.join(D4, "e2_second.json"))):
        o = [r for r in E if (r["m"], r["alpha"], r["fit"]) == (d["m"], d["alpha"], d["fit"])]
        if o: o = o[0]; z = dict(m=d["m"], alpha=d["alpha"], fit=d["fit"], P=[o["P"], d["P"]], r=[o["r_shift"], d["r_shift"]], scatter={str(a["mu_at_release"]): [o["scatter"][list(o["mu"]).index(a["mu_at_release"])], a["scatter"]] for a in d["rows"] if a["mu_at_release"] in o["mu"]}); out["second_engine"].append(z); print(slim(z))
save("summary.json", out)
