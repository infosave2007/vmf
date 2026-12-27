"""C10: what the upper estimate of the isolated channel rests on. Published law and b=0.03, energy cap on or off, decay inside the star on (0.3 sqrt(y delta/m) Gamma must be slower than the growth at the critical mass) or off. Also the two published numbers b=0.03 and 0.7."""
from v4_shares import *
def rate(m, al): y = math.sqrt(8*math.pi*al/.866); return max(.3*math.sqrt(y*2*(MUC/2.062)**2*MP/m), 1.)*al
def best(s, m, al, b, cap, dec):
    top = (0., None, None); T = 2/3/al; g = rate(m, al) if dec else 0.
    for mu in np.geomspace(1.01*MUC, s.mu1*1e6, 160):
        x = MUC/mu
        def ok(nu):
            h = s.halo(mu, nu); e2 = h[2]**2/(2*GAM*mu*mu)
            if cap and x**3 > 1.33*e2: return False
            tau = (1+x**3/e2)**3*(1-x)**-5; t = tau*tgr(h, b); gr = 1/(t*(9*x**3/e2/(1+x**3/e2)+5*x/(1-x)))          # dlnx/dt from the law
            return t+2/3/h[0] < T and gr > g
        if not ok(60.): continue
        lo, hi = .3, 60.
        for _ in range(45): a = .5*(lo+hi); (lo, hi) = (lo, a) if ok(a) else (a, hi)
        q = erfc(hi/math.sqrt(2))*x
        if q > top[0]: top = (q, hi, 1/x)
    return top
if __name__ == "__main__":
    out = []
    for r in json.load(open("../E3_stars/p1_map.json")):
        m, al = r["m_GeV"], r["alpha"]; s = near(m); l = lim(CRIT/m, Tdec(m, al)); o = dict(m_GeV=m, alpha=al, limit=l, builder_high=r["high"])
        for b in (.03, .7):
            for cap in (0, 1):
                for dec in (0, 1): q = best(s, m, al, b, cap, dec); o["b%g_cap%d_decay%d" % (b, cap, dec)] = dict(share=q[0], nu=q[1], halo_over_Mc=q[2])
        out.append(o)
        if al == max(z["alpha"] for z in json.load(open("../E3_stars/p1_map.json")) if z["m_GeV"] == m): print(m, "%.1e lim %.1e bld %.1e" % (al, l, r["high"]), {k: "%.1e nu%.1f M%.0f" % (v["share"], v["nu"] or 0, v["halo_over_Mc"] or 0) for k, v in o.items() if isinstance(v, dict)}, flush=True)
    json.dump(out, open("v4b_isolated.json", "w"), indent=0, default=float)
    for k in ("b0.03_cap0_decay0", "b0.03_cap1_decay0", "b0.03_cap0_decay1", "b0.03_cap1_decay1", "b0.7_cap0_decay0"): print(k, "points above the limit", sum(o[k]["share"] > o["limit"] for o in out), "of", len(out), "m>=60 upper edge", [(o["m_GeV"], "%.1e" % (o[k]["share"]/o["limit"])) for o in out if o["m_GeV"] >= 60 and o["alpha"] > 1.6e-20*o["m_GeV"]/2])
