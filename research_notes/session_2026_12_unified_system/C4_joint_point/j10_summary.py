"""Rule of BRIEF_C point by point on the grid, edges and largest rectangles, from the result files (no new physics)."""
from jclass import *
R = lambda f: json.load(open(os.path.join(HERE, f))); G = R("j2_grid.json"); Fi = R("j2_fits.json"); E5 = R("j5_edges.json"); C2 = json.load(open(os.path.join(ROOT, "C2_noise", "n2_class.json")))
X = [.2, .3, .5, .8, 1., 1.5, 2., 3., 4., 5., 7., 10.]; Q = [0., .0151, .1, .1807, .3, .4, .4913]; fits_ = sorted(FITS); D1 = [f for f in fits_ if f.endswith("d1")]
ref = {(r["m"], r["fit"]): r for r in Fi}; fx = {f: math.exp(np.mean([math.log(ref[m, f]["k2_over_T"]/ref[m, BASE]["k2_over_T"]) for m in (1e-15, 1e-14, 1e-13, 1e-12)])) for f in fits_}
def noise_part(s, x2, r):
    if x2 > 10: return 0. if x2 > 12 else 1e-4
    at = lambda z: float(np.interp(r, Q, [C2[s][z][str(q)]["gauss"] for q in Q])); inf = at("inf"); return float(np.exp(np.interp(math.log(max(x2, .2)), np.log(X), np.log([max(at(str(x))-inf, 1e-6) for x in X]))))
def pen10(r, x2): p = {f: quad_pen(f, r)+noise_part(f, x2*fx[f], r) for f in fits_}; w = max(p, key=p.get); return w, p[w]
def worst_ratio(key, al):   # spread of the worst fit over the main one at the same m
    return None
if __name__ == "__main__":
    out = {"k_over_T_factor": fx, "grid": []}; CH = ["m+quintic", "m+septic", "m3+quintic", "m3+septic", "closed+quintic", "closed+septic", "fermi+quintic", "fermi+septic"]
    for r in G:
        if "fail" in r: out["grid"].append(r); continue
        w, p = pen10(r["r_shift"], r["k2_over_T"]); l5, st, up = strip(r["m"]); it = {"1": r["cycles"] == 5 and r["phase_change"] < 1e-5 and abs(r["Om_ratio"]-1) < 1e-3 and abs(r["zeq_ratio"]-1) < 1e-3, "2": p < 2, "4": l5 < r["alpha"] < up, "5": abs(r["fNL"]+.9) < 10.2 and abs(r["S_over_zeta"]) < .01, "6": r["dNeff_gravitons_max"] < .17, "7": r["cycles"] == 5}
        o = dict(m=r["m"], alpha=r["alpha"], m_GeV=r["m_GeV"], T_dec_GeV=r["T_dec_GeV"], penalty_worst=[w, p], items_without_3=it, item3={c: r["spread"][c] < .05 for c in CH}, spread={c: r["spread"][c] for c in CH}, failed_main="".join(k for k, v in {**it, "3": r["spread"]["m+quintic"] < .05}.items() if not v)); out["grid"].append(o)
    for m in sorted({r["m"] for r in out["grid"]}): print("%.0e" % m, " ".join("%.0e:%s" % (r["alpha"], ("ok" if not r["failed_main"] else "x"+r["failed_main"])+"%s" % ("" if r["item3"]["m3+quintic"] else "v")) for r in out["grid"] if r["m"] == m))
    # shift edge in m
    ms = sorted({r["m"] for r in G}); rs = {m: [r["r_shift"] for r in G if r["m"] == m and "r_shift" in r and r["alpha"] <= 1e-18][-1] for m in ms}; f = PchipInterpolator(np.log(ms), [rs[m] for m in ms])
    out["m_edge_item2"] = {n: math.exp(brentq(lambda x: quad_pen(n, float(f(x)))-2, math.log(1e-14), math.log(1e-11))) if quad_pen(n, float(f(math.log(1e-11)))) > 2 else None for n in fits_}; mp = min(v for v in out["m_edge_item2"].values() if v)
    def fs1(n, r):
        import importlib; return quad_pen(n, r)/.86
    out["m_edge_item2_fsky1"] = {n: math.exp(brentq(lambda x: fs1(n, float(f(x)))-2, math.log(1e-15), math.log(1e-11))) if fs1(n, float(f(math.log(1e-11)))) > 2 else None for n in fits_}
    mv = min(v["m_vacuum_5pc"] for v in E5["vacuum"]); out["m_edge_item3_vacuum"] = mv; print("edges in m: penalty", mp, "vacuum", mv, out["m_edge_item2_fsky1"])
    lo = lambda m, s: strip(m)[1 if s else 0]; up = lambda m: strip(m)[2]
    def am(kind):
        q = {}
        for e in E5["edges"]:
            if e["kind"] == kind and e["alpha_item3"]: q.setdefault(e["m"], []).append(e["alpha_item3"])
        x = sorted(q); return lambda m: math.exp(np.interp(math.log(m), np.log(x), [math.log(min(q[z])) for z in x])) if x[0]*.999 <= m <= x[-1]*1.06 else 0.
    amq, ams = am("quintic"), am("septic"); REG = {"main functions": (lambda m: min(up(m), amq(m)), 1.2e-13), "switch-off septic, Gamma=alpha m": (lambda m: min(up(m), ams(m)), mp), "channel closed or m^3, quintic": (up, mv), "both replaced": (up, mp)}; out["regions"] = {}
    M = np.exp(np.linspace(math.log(1.5e-17), math.log(5e-13), 1400))
    for n, (u, cap) in REG.items():
        for s in (0, 1):
            ok = [(m, lo(m, s), u(m)) for m in M if m <= cap and u(m) > lo(m, s)]
            if not ok: out["regions"][n+(" strict BBN" if s else "")] = None; print(n, s, None); continue
            best = (0,)
            L = np.log10(np.array(ok))
            for i in range(0, len(L), 6):
                for j in range(i, len(L), 6):
                    h = L[i:j+1, 2].min()-L[i:j+1, 1].max(); w = L[j, 0]-L[i, 0]
                    if h > 0 and h*w > best[0]: best = (h*w, w, h, 10**L[i, 0], 10**L[j, 0], 10**L[i:j+1, 1].max(), 10**L[i:j+1, 2].min())
            sq = max(min(L[j, 0]-L[i, 0], L[i:j+1, 2].min()-L[i:j+1, 1].max()) for i in range(0, len(L), 6) for j in range(i, len(L), 6)); d = dict(m_min=ok[0][0], m_max=ok[-1][0], decades_m=L[-1, 0]-L[0, 0], max_decades_alpha=float((L[:, 2]-L[:, 1]).max()), largest_rectangle=dict(decades_m=best[1], decades_alpha=best[2], m=best[3:5], alpha=best[5:7]) if len(best) > 1 else None, largest_square_decades=float(sq)); out["regions"][n+(" strict BBN" if s else "")] = d; print(n, s, json.dumps(slim(d)))
    save("j10_summary.json", slim(out))
