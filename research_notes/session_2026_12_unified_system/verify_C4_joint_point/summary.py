"""Edges and squares from the own result files; upper mass edge of the shift penalty with direct CLASS shifts."""
from pts import *
R = lambda f: json.load(open(HERE+"/"+f)); out = {}
rs = {}
for m in (2.4e-13, 6e-13, 8e-13): J = Joint("pd_d1", m, 1e-22, qtab(), .01544); rs[m] = float(J.r)
for n in ("main", "friction", "septic", "both"):
    for r in R(f"pts_{n}.json"): rs.setdefault(r["m"], r["r_shift"])
x = sorted(rs); f = lambda r: float(np.exp(np.interp(r, [rs[m] for m in x], np.log(x)))); E = R("pen_edge.json")["pd_d1"]; out["r_of_m"] = {str(m): rs[m] for m in x}; out["m_edge_item2"] = f(E["r_at_2"]); out["m_edge_item2_fsky1"] = f(E["r_at_2_fsky1"])
e = R("edges.json"); a = sorted([(r["total_at_5MeV"], r["m"]) for r in e if r["fit"] == "pd_pantheonplus_d1"]); b = sorted([(r["total_at_5MeV"], r["m"]) for r in e if r["fit"] == "pd_d1"]); g = lambda t: float(np.exp(np.interp(.05, [q[0] for q in t], np.log([q[1] for q in t])))); out["sliver_m"] = [g(b), g(a)]; out["sliver_decades"] = log(g(a)/g(b))/log(10)
S = [r for r in R("shapes.json") if "fail" not in r and r["alpha_5MeV"]]; a5 = lambda m: 10**brentq(lambda q: Tdec(m, 10**q)/.005-1, -30, -16)
for c in ("off 31.2-34", "off 32.5-34", "C step 8", "C step 5"):
    t = {}
    for r in S:
        if r["case"] == c: t[r["m"]] = min(t.get(r["m"], 1.), r["alpha_item3"] or 1e-40)
    X = sorted(t); am = lambda m: exp(np.interp(log(m), np.log(X), [log(t[q]) for q in X])); rr = {r["m"]: r["r_shift"] for r in S if r["case"] == c}; cap = min(X[-1], float(np.exp(np.interp(E["r_at_2"], [rr[q] for q in X], np.log(X)))))
    for lab, lo in (("5 MeV", a5), ("5.96 MeV with Gamma=3H", lambda m: 4.7715e-23/(m*2.2e16**2/MP))):
        M = np.geomspace(X[0], cap, 120); u = np.log10([am(m) for m in M]); l = np.log10([lo(m) for m in M]); sq = max([min(log(M[j]/M[i])/log(10), u[i:j+1].min()-l[i:j+1].max()) for i in range(120) for j in range(i, 120)]); ok = M[u > l]; out[f"{c} | {lab}"] = dict(m_range=[ok[0], ok[-1]] if len(ok) else None, max_decades_alpha=float((u-l).max()), largest_square=float(max(sq, 0)), m_cap=cap)
print(json.dumps(out, indent=1, default=float)); json.dump(out, open(HERE+"/summary.json", "w"), indent=0, default=float)
