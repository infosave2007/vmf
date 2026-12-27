"""Main numbers in one file, read from the result files. The upper mass is 26 GeV (computed and passing), not the interpolated 28.9 GeV."""
import json, os, math
import l6_map as L
HERE = L.HERE; T = L.table(); d = json.load(open(os.path.join(HERE, "l6_map.json"))); o = dict(verdict="WINDOW_OPEN", unit_mass_GeV=1.98767e14, regions={}, edges=[])
for k, v in d.items():
    if isinstance(v, dict) and "rows" in v:
        opt = dict(L.BASE, sn="without" not in k, had=k != "no hadronic limit", wf=2. if "Majorana" in k else .5 if "half" in k else 1., labf=3. if "3 times" in k else 10. if "10 times" in k else 1., dec=2. if k.startswith("2 dec") else 1., rect=k.startswith("rect")); fl = tuple(f for f in L.FL if k.startswith(f+" ") or k.endswith(f+" only")) or L.FL
        f = lambda m: L.alpha_range(m, T, opt, fl) is not None; a, b = .3, 26.
        for _ in range(9): c = math.sqrt(a*b); a, b = (a, c) if f(c) else (c, b)
        A = [L.alpha_range(m, T, opt, fl) for m in (b*1.001, 26.)]; o["regions"][k] = dict(m_lo_GeV=b, m_hi_GeV=26., decades_m=math.log10(26/b), alpha_common=[max(x[0] for x in A), min(x[1] for x in A)], decades_alpha=math.log10(min(x[1] for x in A)/max(x[0] for x in A))); print(k, o["regions"][k])
for m in (1.6, 2., 3., 5., 10., 20., 26.):
    a = L.alpha_range(m, T); al = math.sqrt(a[0]*a[1]); p = L.point(m, al, T); o["edges"].append(dict(m_GeV=m, m=m/1.98767e14, alpha=a[:2], alpha_middle=al, M_N={f: [p[f]["M_lo"], p[f]["M_hi"]] for f in L.FL}, U2_at_best={f: p[f].get("best_U2") for f in L.FL}, best_M={f: p[f].get("best_M") for f in L.FL}, noise_U2=math.sqrt(L.res(m)/a[1]))); print(o["edges"][-1])
json.dump(o, open(os.path.join(HERE, "summary.json"), "w"), indent=0, default=float)
