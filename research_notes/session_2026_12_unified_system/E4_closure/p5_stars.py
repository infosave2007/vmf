"""Black holes from stars of chi, three channels. Limits: beta' of arXiv:2002.12778, formula (28) between 2.5e13 and 2.4e14 g, two independent readings of its figures by eye (E3 and its checker); strict = smaller, loose = larger.
Isolated star: published law (1+x^3/eps^2)^3 (1-x)^-5 = t/t_gr (arXiv:2305.01005, 2611.30321), t_gr = b 4 sqrt2/(27 pi ln)(R/v)(mvR)^3; b=0.03 or 0.7. cap: x^3 < 1.33 eps^2 (energy of the halo). dec: growth at the critical mass faster than the decay inside the star, q sqrt(g) Gamma, q from the caller.
Merged stars, timing version: a small halo makes its star first (time t_s) and sinks in its host afterwards; the host is not swallowed before (extended Press-Schechter); the whole sinking time is shorter than the life of the critical star; energies of the stars add."""
from p0_lib import *
R1 = ([9.5, 9.95, 10.1, 10.4, 11, 11.5, 11.8, 12.1, 12.6, 13.1, 13.2, 13.4], [-18.8, -19.2, -22, -23.8, -23.8, -23.9, -23.5, -23.7, -23.2, -22.9, -24.5, -28.5]); R2 = ([8.95, 9.2, 9.8, 9.9, 10., 10.2, 10.4, 11.5, 11.8, 12.1, 12.5, 13.05, 13.15, 13.4], [-17., -18.4, -18.9, -18., -21., -22.8, -23.8, -23.9, -23.5, -23.7, -23.4, -23., -24.5, -28.8]); HI = ([14.38, 14.65, 14.7, 14.75, 15., 15.5, 16., 16.5, 17., 17.3], [-26.2, -27.4, -28., -25.5, -24.2, -22.2, -20.5, -19., -17.3, -17.])
def beta(M, strict):
    l = np.log10(np.atleast_1d(M)); a, b = np.interp(l, *R1), np.interp(l, *R2); lo = np.minimum(a, b) if strict else np.maximum(a, b); mid = np.log10(3e-30)+3.1*(l-13); return 10**np.where(l < 13.4, lo, np.where(l < 14.38, mid, np.interp(l, *HI)))
def lim(M, T, strict=True): return beta(M, strict)/7.06e-18*(np.atleast_1d(M)/1e15)**-.5*3.64e-9*.67**2/(.75*T)
def mg(mu, m): return mu*8*math.pi*MP*MP/m*GEVG
G0 = 4*math.sqrt(2)/(27*math.pi)
def tgr(mu, H, h, b): R, v = h.size(mu, H); z = R*v; return b*G0*R/v*z**3/math.log(z), v
def iso(h, m, al, b=.03, cap=False, q=0.):
    """best share per class of halos (x=ln mu/mu1, nu), its halo mass; g at the critical mass"""
    T = 2/3/al; g = y_of(al)*2*(MUC/2.062)**2*MP/m; rate = max(q*math.sqrt(g), 1.)*al if q else 0.; best = (0., 0., 0.); w = []
    for x in np.linspace(math.log(1.02*MUC/h.mu1), 16, 110):
        mu = h.mu1*math.exp(x); s = MUC/mu
        def ok(nu):
            H = float(h.Hc(x, nu)); tg, v = tgr(mu, H, h, b); e2 = v*v/(2*GAM*mu*mu)
            if cap and s**3 > 1.33*e2: return False
            t = tg*(1+s**3/e2)**3*(1-s)**-5; gr = 1/(t*(9*s**3/e2/(1+s**3/e2)+5*s/(1-s))); return t+2/3/H < T and gr > rate
        if not ok(60.): continue
        lo, hi = .3, 60.
        for _ in range(36): c = (lo+hi)/2; lo, hi = (lo, c) if ok(c) else (c, hi)
        z = float(erfc(hi/math.sqrt(2)))*s; w.append((z, mu, hi)); best = max(best, w[-1])
    return best, w
def excess(w, m, T, strict=True, grow=True):
    """largest share over limit; grow: hole mass anywhere between critical and the whole halo, share grows with it"""
    e = 0.
    for z, mu, nu in w:
        if z <= 0: continue
        k = np.geomspace(1, max(mu/MUC, 1.0001), 40) if grow else np.array([1.]); e = max(e, float(np.max(z*k/lim(mg(MUC*k, m), T, strict))))
    return e
def P_un(h, x, H, Hb, big=1.1):
    """probability that a halo (x) that exists at H is not inside a halo exp(big) times heavier at Hb; extended Press-Schechter"""
    S1, S0 = float(h.S(x))**2, float(h.S(x+big))**2; w1, w2 = DC*(H/h.H1)**(2/3), DC*(Hb/h.H1)**(2/3)
    if w2 >= w1*(1-1e-9): return 1.
    if S1 < S0*(1+1e-6): return w2/w1
    u = np.linspace(1e-5, 1-1e-6, 1500); S2 = S0+(S1-S0)*u*u; p = (S1/(S2*(S1-S2)))**1.5*w2*(w1-w2)/w1/math.sqrt(2*math.pi)*np.exp(-(w2*S1-w1*S2)**2/(2*S1*S2*(S1-S2))); return float(min(1., np.trapezoid(p, S2)))
def merged(h, m, al, q=.3, b=.7, slope=.35, seeds=False, timing=True):
    """share of matter in critical stars made by mergers. b: formation time; slope: loss of small halos per e-fold (continued trend of E2, 0.27-0.39); seeds: stars born at the collapse of the halo with 0.015 of the critical mass (core-halo relation, D3) instead of the slow growth"""
    y = y_of(al); rate = lambda mu: max(q*math.sqrt(y*2*(mu/2.062)**2*MP/m), 1.)*al; best = (0., None)
    for nu1 in (1., 1.5, 2., 3.):
        H = float(h.Hc(0., nu1)); tg, v = tgr(h.mu1, H, h, b); E = 1.33*.5*h.mu1*v*v
        for f in ((1.,) if seeds else (.02, .05, .1, .3, .8)):
            m1 = .015*MUC*nu1**.5 if seeds else (f*E/GAM)**(1/3); ts = 2/3/H+(0. if seeds else tg*(1+1.33*f)**3); need = (MUC/m1)**3
            if ts > 2/3/al or rate(m1)*ts > 1: continue
            xs = max(2/3*math.log(ts*1.5*H), 0.); sv = min(1., .1*math.exp(-slope*max(xs-2, 0.)))          # survivors when the star is ready
            for x in np.linspace(math.log(max(need/sv, 10.)), math.log(max(need/sv, 10.))+14, 15):
                N = math.exp(x)
                for nu in (1., 1.5, 2., 2.5, 3., 4., 5., 6., 7.):
                    Hh = float(h.Hc(x, nu)); R, vv = h.size(N*h.mu1, Hh); tf = N/12/math.log(N)*R/vv; t0 = 2/3/Hh; t = max(ts, t0)+tf if not timing else t0+tf
                    if Hh > 1.5*H: continue
                    if timing and t < ts: continue                       # sinks before the star is ready
                    if t > 2/3/al or rate(MUC)*min(tf, t) > 1: continue
                    z = float(erfc(nu/math.sqrt(2))*(erfc(nu1/math.sqrt(2))))*P_un(h, x, Hh, 2/3/t)*MUC/(N*h.mu1)
                    if z > best[0]: best = (z, dict(nu1=nu1, nu=nu, stars=need, survivors=sv, host=N, star=m1/MUC, t_star_over_t_decay=ts*1.5*al, t_over_t_decay=t*1.5*al))
    return best
def merged_upper(h, m, al):
    """nothing lost: stars of any halo with the published growth and b=0.03, 70 percent of the mass kept at each merger (N=(M_c/m1)^(1/(1+log2 0.7))), decay only with the mean width, no condition on the host"""
    best = 0.; T = 2/3/al
    for nu1 in (.5, 1., 2., 3., 5., 7.):
        H = float(h.Hc(0., nu1)); tg, v = tgr(h.mu1, H, h, .03); e2 = v*v/(2*GAM*h.mu1**2)
        for f in (1., .3, .1, .03, .01, .003, 0.):
            m1 = min(f*(1.33*e2)**(1/3)*h.mu1, MUC) if f else .015*MUC; ts = tg*(1+1.33*f**3)**3 if f else 0.
            if ts+2/3/H > T: continue
            N = max((MUC/m1)**(1/(1+math.log2(.7))), 1.)
            for nu in (.7, 1., 2., 3., 5., 7.):
                Hh = float(h.Hc(math.log(N), nu)); R, vv = h.size(N*h.mu1, Hh); tf = N/12/max(math.log(N), 1.)*R/vv if N > 1.5 else 0.
                if 2/3/Hh+tf > T: continue
                best = max(best, float(erfc(max(nu, nu1)/math.sqrt(2)))*min(1., MUC/(N*h.mu1)*N*.7**math.log2(max(N, 1.))))
    return best
def point(m, al):
    h = Halo(m); T = T_dec(m, al); o = dict(m_GeV=m, alpha=al, T_dec=T, limit_loose=float(lim(mg(MUC, m), T, False)[0]), limit_strict=float(lim(mg(MUC, m), T)[0]), g_critical=y_of(al)*2*(MUC/2.062)**2*MP/m)
    for k, a in {"iso_upper": dict(), "iso_upper_decay_0.19": dict(q=.19), "iso_upper_decay_0.002": dict(q=.002), "iso_central": dict(cap=True, q=.3), "iso_central_b0.7": dict(cap=True, q=.3, b=.7)}.items(): z, w = iso(h, m, al, **a); o[k] = z[0]; o[k+"_excess"] = excess(w, m, T); o[k+"_excess_no_growth"] = excess(w, m, T, False, False)
    for k, a in {"merge_timing": dict(), "merge_timing_b0.03": dict(b=.03), "merge_seeds": dict(seeds=True), "merge_seeds_q1_slope0.6": dict(seeds=True, q=1., slope=.6), "merge_timing_q1_slope0.6": dict(q=1., slope=.6), "merge_no_timing": dict(timing=False, b=.03)}.items(): z, d = merged(h, m, al, **a); o[k] = z; o[k+"_excess"] = z/o["limit_loose"]; o[k+"_d"] = d
    o["merge_upper"] = merged_upper(h, m, al); o["merge_upper_excess"] = o["merge_upper"]/o["limit_strict"]
    Ms = np.geomspace(mg(MUC, m), 1e17, 300); o["direct_beta"] = .0556*h.sH**5; o["direct_excess"] = float(np.max(o["direct_beta"]/lim(Ms, T))); return o
if __name__ == "__main__":
    from multiprocessing import Pool
    A = json.load(open(os.path.join(OUT, "p2_region.json")))["rows"]; P = [(r["m_GeV"], float(a)) for r in A[::3]+[A[-1]] for a in np.geomspace(r["alpha"][0], min(r["alpha"][1], r["loop"]), 9)]
    with Pool(2) as p: O = p.starmap(point, P, chunksize=2)
    sg = lambda v: {k: sg(z) for k, z in v.items()} if isinstance(v, dict) else None if v is None else float("%.4g" % v); json.dump([sg(o) for o in O], open(os.path.join(OUT, "p5_stars.json"), "w")); f = lambda x: "%.0e" % x if x else "0"
    print("m alpha limit | isolated: excess upper(grow) / with decay .19 / .002 / central | merged excess timing, b.03, seeds, seeds hard, timing hard, no timing | direct")
    for o in O: print("%6.4g %.1e %s | " % (o["m_GeV"], o["alpha"], f(o["limit_loose"])), *[f(o[k+"_excess"]) for k in ("iso_upper", "iso_upper_decay_0.19", "iso_upper_decay_0.002", "iso_central", "iso_central_b0.7")], "|", *[f(o[k+"_excess"]) for k in ("merge_timing", "merge_timing_b0.03", "merge_seeds", "merge_seeds_q1_slope0.6", "merge_timing_q1_slope0.6", "merge_no_timing")], "|", f(o["direct_excess"]))
