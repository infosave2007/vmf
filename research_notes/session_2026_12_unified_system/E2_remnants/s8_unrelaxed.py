"""Strictest cut: only clumps whose wave relaxation time is longer than the time of release count (relaxed ones are thrown away). Tables r128 and b96 together, share/10, fastest escape."""
import s4_map as MAP
from s6_edges import *
MAP.BINS = BINS+X9(); MAP.GR = sorted(set(b[3] for b in MAP.BINS)); o = {}
for nm, k in (("any N", "any"), ("pions", "pion"), ("strongest", None)):
    for m in (1.64, 2, 3.5, 5, 7, 10, 14, 20, 26, 35, 45, 60, 80): r = scan(lambda m, a: MAP.excess_low(m, a, relax=True)[k or st(m)]/10, m); o["%s %g" % (nm, m)] = r; print(nm, m, None if r is None else ("%.2g..%.2g" % (r["alpha_from"], r["alpha_to"]), "ALL" if r["whole_range"] else "", "holes" if r["holes"] else ""))
MAP.BINS, MAP.GR = BINS, sorted(set(b[3] for b in BINS))
def edge(f, a, lo, hi):
    for _ in range(14): c = math.sqrt(lo*hi); lo, hi = (c, hi) if f(c, a) > 1 else (lo, c)
    return lo
o["edges in m at fixed alpha"] = {"%g" % a: dict(violated_any_N=edge(V["violated: share/10, any N"], a, 10, 400), violated_pions=edge(V["violated: share/10, pions"], a, 10, 900), harmless_above=edge(V["not harmless, with stars"], a, 10, 6000)) for a in (2.5e-23, 1e-22, 6.5e-22, 3e-21, 1.7e-20)}
print(json.dumps(o["edges in m at fixed alpha"])); json.dump(o, open(os.path.join(HERE, "s8_unrelaxed.json"), "w"), indent=0, default=float)
