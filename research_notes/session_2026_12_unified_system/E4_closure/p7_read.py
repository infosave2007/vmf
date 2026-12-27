"""Reading of the map: status table, rectangles, item at each edge, variants (asymmetry of neutrinos, other limits, central estimates of stars)."""
from p6_map import *
O = json.load(open(os.path.join(os.environ["UNI_SCRATCH"], "work_e_close", "map_full.json"))); N = (len(MS), len(AG)); ja = lambda a: int(np.argmin(abs(np.log(AG/a)))); I = np.zeros(N, bool); C = {}
for o in O: I[o["i"], ja(o["alpha"])] = True
def arr(k):
    A = np.full(N, np.nan)
    for o in O: A[o["i"], ja(o["alpha"])] = o[k]
    return A
D = {k: arr(k) for k in ("delay_low", "delay_mid", "delay_high", "late_low", "late_low_E2limit", "late_low_strong", "late_high", "star_upper", "star_central", "star_hard", "direct", "star_iso_upper_decay")}
with np.errstate(invalid="ignore"):
    V1, V2 = I & (D["delay_low"] > .1), I & (D["late_low"] > 1); V = V1 | V2; U1, U2, U3 = I & (D["delay_high"] > .1), I & (D["late_high"] > 1), I & (D["star_upper"] > 1); H = I & ~(V | U1 | U2 | U3); clean = I & ~(V | U1 | U2); r = {}
    S = {"harmless, all items": H, "not violated (undecided or harmless)": I & ~V, "violated": V, "harmless apart from stars": clean, "not violated, late limit of E2 instead of own": I & ~(V1 | (D["late_low_E2limit"] > 1)), "violated, late limit of E2": I & (V1 | (D["late_low_E2limit"] > 1)), "violated, strongest class of N": I & (V1 | (D["late_low_strong"] > 1)),
         "violated with the middle estimate of the delay": I & (V2 | (D["delay_mid"] > .1)), "not violated with the middle estimate of the delay": I & ~(V2 | (D["delay_mid"] > .1)), "stars central below limit": I & (D["star_central"] < 1), "stars central below limit and rest not violated": I & ~V & (D["star_central"] < 1), "stars central below limit and rest harmless": clean & (D["star_central"] < 1), "stars hard-condition below limit and rest harmless": clean & (D["star_hard"] < 1), "stars hard-condition below limit and rest not violated": I & ~V & (D["star_hard"] < 1)}
for e in ("eta03", "eta1"):
    L = np.array([[a >= g["low_"+e] for a in AG] for g in RG]); S["harmless apart from stars, asymmetry "+e] = clean & L; S["not violated, asymmetry "+e] = I & ~V & L; S["region, asymmetry "+e] = I & L
f3 = lambda x: [float("%.3g" % z) for z in x]
for k, G in S.items(): a, b = rect(G), rect(G, False); r[k] = dict(cells=int(G.sum()), square=a and {q: f3(z) for q, z in a.items()}, largest_area_with_both_sides_1_decade=b and {q: f3(z) for q, z in b.items()} if b and min(b["decades"]) >= .99 else None); print(k, "|", r[k]["cells"], "of", int(I.sum()), "|", r[k]["square"], "|", r[k]["largest_area_with_both_sides_1_decade"])
print("\nmap: V violated (d delay, l late energy, b both), h harmless, s only stars open, ? other items open too; alpha from %.1e by 0.1 decade" % AG[0]); rows = []
for i, m in enumerate(MS):
    t = "".join("." if not I[i, j] else "b" if V1[i, j] and V2[i, j] else "d" if V1[i, j] else "l" if V2[i, j] else "h" if H[i, j] else "s" if clean[i, j] else "?" for j in range(N[1])); rows.append(t); print("%7.4g %s" % (m, t))
g = lambda x: float("%.3g" % x); print("\nstar excess: smallest and largest over the not violated part; central, hard"); q = I & ~V
for k in ("star_upper", "star_central", "star_hard", "star_iso_upper_decay", "direct"): z = D[k][q]; print(k, "min %.2g median %.2g max %.2g, points below 1: %d of %d" % (z.min(), np.median(z), z.max(), (z < 1).sum(), q.sum()))
ed = []
for i, m in enumerate(MS):
    h = Halo(m); a0, a1 = RG[i]["alpha"][0], min(RG[i]["alpha"][1], RG[i]["loop"]); e = dict(m_GeV=g(m), region=f3([a0, a1]), late_violated=[f3(z) for z in edge(lambda a: low_x(h, m, a)[0], a0, a1, 16)], late_not_harmless=[f3(z) for z in edge(lambda a: high_x(h, m, a)[0], a0, a1, 9)], delay_violated_above=g(.0143*m/MP), delay_not_harmless_above=g(.00233*m/MP)) if i % 3 == 0 or i == len(MS)-1 else None
    if e: ed.append(e); print(e, flush=True)
json.dump(dict(rectangles=r, map=dict(m_GeV=f3(MS), alpha_first=float(AG[0]), step_decades=.1, rows=rows), edges=ed, star_excess_not_violated={k: dict(min=g(D[k][q].min()), median=g(np.median(D[k][q])), max=g(D[k][q].max()), below_1=int((D[k][q] < 1).sum()), of=int(q.sum())) for k in ("star_upper", "star_central", "star_hard", "star_iso_upper_decay", "direct")}), open(os.path.join(OUT, "p7_result.json"), "w"), indent=0)
