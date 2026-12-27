"""Shift of the edges when the limits are 10 times stricter or softer (read by eye at 30 GeV), and numbers at the main points."""
from s6_edges import *
VV = {"violated any N, limit/10": lambda m, a: excess_low(m, a)["any"], "violated any N, limit x10": lambda m, a: excess_low(m, a)["any"]/100, "not harmless with stars, limit/10": lambda m, a: 10*V["not harmless, with stars"](m, a), "not harmless with stars, limit x10": lambda m, a: .1*V["not harmless, with stars"](m, a)}
if __name__ == "__main__":
    o = {k: {"%g" % m: scan(f, m) for m in (14, 26, 45, 80, 127, 200, 330, 600, 1000, 2000)} for k, f in VV.items()}; pts = []
    for m, als in ((2, (2.5e-23, 7e-22, 1.7e-20)), (7, (6.9e-24, 4e-22, 1.7e-20)), (26, (2.5e-23, 2e-22, 1.7e-20)), (60, (2.5e-23, 6.5e-22, 1.7e-20)), (127, (2.5e-23, 6.5e-22, 1.7e-20)), (200, (2.5e-23, 6.5e-22, 1.7e-20)), (600, (2.5e-23, 6.5e-22, 1.7e-20)), (2000, (2.5e-23, 6.5e-22, 1.7e-20))):
        for a in als:
            r = status(m, a); T = np.array([.1, 1., 10., 100.]); rel = {k: [] for k in ("fast", "slow")}
            for k in rel:
                for t in T: rel[k].append(max(sum(sh*max(float(left(m, a, rr, M, k, t))-math.exp(-t*a*m/GEVS), 0) for rr, M, sh, g in BINS if g == G) for G in GR)*.75*T_rh(m, a))
            r.update(T_rh=T_rh(m, a), one_over_Gamma=GEVS/a/m, energy_later_than_0p1_1_10_100s_GeV_per_entropy=rel, waves1=low_w(m, a, 1., X9()), trend=excess_low(m, a, fac=trend), tree=excess_low(m, a, fac=tree)); pts.append(r)
            print("%4g %.1e x %.1f T %.3g | any %.1e pion %.1e str %.1e | waves any %.1e str %.1e | trend any %.1e str %.1e | high %.1e star %.1e | %s %s | E fast %s slow %s" % (m, a, r["x_dec"], r["T_rh"], r["low"]["any"]/10, r["low"]["pion"]/10, r["low"][st(m)]/10, r["waves1"]["any"]/10, r["waves1"][st(m)]/10, r["trend"]["any"], r["trend"][st(m)], r["high"][st(m)], r["star"][st(m)], r["status"], r["harmless_with_stars"], *[["%.0e" % z for z in rel[k]] for k in rel]), flush=True)
    for k, v in o.items(): print(k, {m: None if z is None else ("ALL" if z["whole_range"] else "%.1e..%.1e" % (z["alpha_from"], z["alpha_to"])) for m, z in v.items()})
    json.dump(dict(edges=o, points=pts), open(os.path.join(HERE, "s7_vary.json"), "w"), default=lambda z: float("%.4g" % z), indent=0)
