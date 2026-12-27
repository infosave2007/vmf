"""Final map of item (10). Grid: 30 masses, alpha every 0.1 decade inside the region of items (1)-(9) (p2_region.json, capped by the loop edge). Status rules: declared.json."""
from p3_late import *
import p5_stars as ps, sys
RG = json.load(open(os.path.join(OUT, "p2_region.json")))["rows"]; MS = [r["m_GeV"] for r in RG]; AG = 10**np.arange(-25.1, -15.95, .1)
def cell(a):
    i, al = a; m = MS[i]; h = Halo(m); o = dict(i=i, m=m, alpha=al); o["delay_low"] = shift(al, m, .67, 0, .9, "fast"); o["delay_high"] = shift(al, m, 2.7, 10, 1., "slow"); o["delay_mid"] = shift(al, m, 1., 0, 1., "slow")
    o["late_low"], o["late_low_t"] = low_x(h, m, al); o["late_low_E2limit"] = low_x(h, m, al, kind="E2")[0]; o["late_low_strong"] = low_x(h, m, al, kind="strong")[0]; o["late_high"], o["late_high_d"] = high_x(h, m, al); s = ps.point(m, al); o["star_upper"] = max(s["iso_upper_excess"], s["merge_upper_excess"], s["direct_excess"]); o["direct"] = s["direct_excess"]; o["star_iso_upper_decay"] = s["iso_upper_decay_0.19_excess"]
    o["star_central"] = max(s["iso_central_excess_no_growth"], s["iso_central_b0.7_excess_no_growth"], s["merge_timing_excess"], s["merge_seeds_excess"]); o["star_hard"] = max(s["iso_central_b0.7_excess_no_growth"], min(s["merge_timing_q1_slope0.6_excess"], s["merge_seeds_q1_slope0.6_excess"]))
    v = [k for k, c in (("decay time", o["delay_low"] > .1), ("late energy", o["late_low"] > 1)) if c]; u = [k for k, c in (("decay time", o["delay_high"] > .1), ("late energy", o["late_high"] > 1), ("stars", o["star_upper"] > 1)) if c]; o["violated_by"] = v; o["open"] = [k for k in u if k not in v]; o["status"] = "VIOLATED" if v else "HARMLESS" if not u else "UNDECIDED"; return o
def rect(G, square=True, need=None):
    """largest rectangle of true cells: by the shorter side, then by area. Cells are points, so the sides are distances between points"""
    lm, la = np.log10(MS), np.log10(AG); best = ((-1., -1.), None)
    for i in range(len(MS)):
        run = np.ones(len(AG), bool)
        for j in range(i, len(MS)):
            run &= G[j]
            if not run.any(): break
            k = 0
            while k < len(AG):
                if run[k]:
                    e = k
                    while e+1 < len(AG) and run[e+1]: e += 1
                    w, t = lm[j]-lm[i], la[e]-la[k]; key = (min(w, t), w*t) if square else ((w*t if min(w, t) >= .99 else -1.), min(w, t))
                    if key > best[0]: best = (key, dict(m_GeV=[MS[i], MS[j]], alpha=[float(AG[k]), float(AG[e])], decades=[float(w), float(t)]))
                    k = e+1
                else: k += 1
    return best[1]
if __name__ == "__main__":
    J = [(i, float(a)) for i, r in enumerate(RG) for a in AG if r["alpha"][0] <= a <= min(r["alpha"][1], r["loop"]*1.0001)]; print(len(J), "points", flush=True)
    from multiprocessing import Pool
    with Pool(2) as p: O = p.map(cell, J, chunksize=8)
    json.dump(O, open(os.path.join(os.environ["UNI_SCRATCH"], "work_e_close", "map_full.json"), "w"), default=float); keep = ("i", "alpha", "status", "delay_low", "delay_mid", "delay_high", "late_low", "late_low_E2limit", "late_low_strong", "late_high", "star_upper", "star_central", "star_hard", "direct"); sg = lambda v: float("%.3g" % v) if isinstance(v, float) else v
    json.dump(dict(m_GeV=[sg(m) for m in MS], columns=keep, points=[[sg(o[k]) for k in keep] for o in O]), open(os.path.join(OUT, "p6_map.json"), "w"), separators=(",", ":"))
