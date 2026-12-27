"""Residual mass y M_N/(2 pi) over the builder's own region (his points stop at alpha=1.85e-21 for m=1.3e-13), precision of the counterterm, verdict."""
import json, math
L = {r["m"]: r["alpha_max"] for r in json.load(open("v4_loop.json"))["limits"]}; U = (2.2e16)**2/2.435e18; H0 = 1.44e-42; rows = []
for m, amax in L.items():
    for al in (4.77e-23/(m*U)/math.sqrt(.75), amax):
        for M in (.1, .45): mr = math.sqrt(8*math.pi*al)*M*m*U/2/math.pi; hi = {1e-14: 8e28, 1.3e-13: 2e29}.get(m, 1.2e29); rows.append(dict(m=m, alpha=al, M_N_over_m=M, over_m=mr/m/U, over_H0=mr/H0, precision_positive=(hi*H0/mr)**2, precision_negative=(.0145*H0/mr)**2))
r = lambda k: [min(z[k] for z in rows), max(z[k] for z in rows)]
A, B = (json.load(open("v5_residual_%s.json" % t)) for t in "AB")
o = dict(verdict="CONFIRMED_WITH_CAVEAT", residual_mass=rows, ranges={k: r(k) for k in ("over_m", "over_H0", "precision_positive", "precision_negative")}, scatter={t: {str(z["mu"]): [z["scatter"], z["scatter_without_squeezing"]] for z in q["rows"]} for t, q in (("A", A), ("B", B))}, enhancement_at_Q_5p2e8=math.sqrt(5.2e8)/math.pi**4*8*math.pi/math.sqrt(.75), decades_alpha_at_m_1e_14=math.log10(L[1e-14]*1e-14*U*math.sqrt(.75)/4.77e-23), decades_with_fNL_10pct=math.log10(1.55e-20*1e-14*U*math.sqrt(.75)/4.77e-23))
json.dump(o, open("v8_summary.json", "w"), indent=0); print(o["ranges"], o["enhancement_at_Q_5p2e8"], o["decades_alpha_at_m_1e_14"], o["decades_with_fNL_10pct"])
