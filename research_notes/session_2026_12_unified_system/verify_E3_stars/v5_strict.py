"""Merger channel with the strictest decay condition: the WHOLE sinking time of N stars must be shorter than the life of the critical star, and optional extra delay factor f on the sinking time. Coefficient q of the decay law 0.3 or 1. Also: smallest q that keeps the isolated channel below the limit."""
from v4b_isolated import *
import v4b_isolated as B
def strict(s, al, m, gain, q, f):
    y = math.sqrt(8*math.pi*al/.866); gc = lambda mu: y*2*(mu/2.062)**2*MP/m; best = (0., None)
    for nu1 in (1., 1.5, 2., 3., 4., 5.):
        h1 = s.halo(s.mu1, nu1); tg = tgr(h1); E = 1.33*.5*s.mu1*h1[2]**2
        for x in (.02, .05, .1, .2, .4, .8):
            m1 = (x*E/GAM)**(1/3); t1 = 2/3/h1[0]+tg*(1+1.33*x)**3; N = (MUC/m1)**(3 if gain == 0 else 1/(1+math.log2(.7)))
            if q*math.sqrt(gc(m1))*al*t1 > 1 or t1 > 2/3/al: continue
            for nu in np.arange(1., 9., .5):
                H = s.halo(N*s.mu1, nu); ts = f*N/12/max(math.log(N), 1)*H[1]/H[2]
                if q*math.sqrt(gc(MUC))*al*ts > 1: continue
                z = erfc(nu/math.sqrt(2))*erfc(nu1/math.sqrt(2))*MUC/(N*s.mu1)
                if z > best[0]: best = (z, dict(nu1=nu1, nu=float(nu), N=N, star=m1/MUC, sink_time_times_critical_rate=q*math.sqrt(gc(MUC))*al*ts))
    return best
if __name__ == "__main__":
    out = []
    for r in json.load(open("../E3_stars/p1_map.json")):
        m, al = r["m_GeV"], r["alpha"]; s = near(m); l = lim(CRIT/m, Tdec(m, al)); o = dict(m_GeV=m, alpha=al, limit=l)
        for q in (.3, 1.):
            for f in (1., 30.): a = strict(s, al, m, 0, q, f); o["q%g_f%g" % (q, f)] = dict(share=a[0], needed_efficiency=l/a[0] if a[0] else None, d=a[1])
        out.append(o)
    json.dump(out, open("v5_strict.json", "w"), indent=0, default=float)
    for k in ("q0.3_f1", "q0.3_f30", "q1_f1", "q1_f30"): e = [o[k]["needed_efficiency"] or 1e99 for o in out]; print(k, "needed efficiency min %.1e max %.1e, points where the channel is closed: %d" % (min(e), max(x for x in e if x < 1e98), sum(x > 1 for x in e)), [(o["m_GeV"], "%.0e" % o["alpha"]) for o, x in zip(out, e) if x > 1])
    print([(o["m_GeV"], o["q0.3_f1"]["d"]) for o in out if o["alpha"] > 1.6e-20*o["m_GeV"]/2])
    # coefficient of the decay law at which the isolated channel reaches the limit, upper edge
    R0 = B.rate; res = []
    for o in out:
        if o["m_GeV"] < 60 or o["alpha"] < 1.6e-20*o["m_GeV"]/2: continue
        s = near(o["m_GeV"]); lo, hi = 1e-7, .3
        for _ in range(18):
            a = math.sqrt(lo*hi); B.rate = lambda m, al: a/.3*R0(m, al)
            if B.best(s, o["m_GeV"], o["alpha"], .03, 0, 1)[0] > o["limit"]: lo = a
            else: hi = a
        res.append(dict(m_GeV=o["m_GeV"], q_needed=hi)); print(res[-1])
    json.dump(dict(points=out, q_needed_for_isolated=res), open("v5_strict.json", "w"), indent=0, default=float)
