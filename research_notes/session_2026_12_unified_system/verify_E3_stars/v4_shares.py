"""V1 limits, V4 isolated channel with the published law, V5 merger channel (needed efficiency), V8 growth of the hole inside its halo. Own functions; first halos from v2_halos.Lin.
Law: (1+x^3/eps^2)^3 (1-x)^-5 = t/t_gr (2611.30321 eq. 3), eps^2=v^2/(2 gamma mu^2), t_gr = b*4 sqrt2/(27 pi ln) (R/v)(mvR)^3 with b=0.03 (eq. 2). Before t_gr there is no star."""
import json, math, numpy as np
from scipy.special import erfc
from v2_halos import *
G0 = math.sqrt(2)*4/(27*math.pi); CRIT = MUC*8*math.pi*MP*MP/1.*GEVG            # g, divided by m in GeV
B5 = np.array([(8.95, -17.), (9.2, -18.4), (9.8, -18.9), (9.9, -18.), (10., -21.), (10.2, -22.8), (10.4, -23.8), (11.5, -23.9), (11.8, -23.5), (12.1, -23.7), (12.5, -23.4), (13.05, -23.), (13.15, -24.5), (13.4, -28.8), (13.6, -28.4)])   # own reading of figures 4 and 5 (BBN, D/H; CMB)
def betap(M):
    """beta' limit; 2.5e13-2.4e14 g formula (28), then the EGB and GGB curves of figure 4 by eye, then the density of matter"""
    l = math.log10(M)
    if l < 13.4: return 10**float(np.interp(l, B5[:, 0], B5[:, 1]))
    if l < 14.38: return 3e-30*(M/1e13)**3.1
    return 10**float(np.interp(l, [14.38, 14.65, 14.7, 14.75, 15., 15.5, 16., 16.5, 17., 17.3], [-26.2, -27.4, -28., -25.5, -24.2, -22.2, -20.5, -19., -17.3, -17.]))
def Tdec(m, al): G = al*m; T = math.sqrt(G*MP); return math.sqrt(G*MP/2)*(90/math.pi**2/(10.75 if T < .2 else 60. if T < 5 else 86.))**.25
def lim(M, T): return betap(M)/7.06e-18*(M/1e15)**-.5*(1.0537e-5*.67**2/2891.)/(.75*T)
L = {g: Lin(g) for g in TAB}; near = lambda m: L[min(TAB, key=lambda q: abs(math.log(q/m)))]
def tgr(h, b=.03): H, R, v, z, _ = h; return b*G0*R/v*z**3/math.log(z)
def star(h, mu, t, b=.03, cap=False):
    tg = tgr(h, b)
    if t <= tg: return 0.
    e2 = h[2]**2/(2*GAM*mu*mu); r = math.log(t/tg); lo, hi = 1e-15, 1-1e-12
    for _ in range(60):
        x = .5*(lo+hi)
        if 3*math.log1p(x**3/e2)-5*math.log1p(-x) < r: lo = x
        else: hi = x
    return min(lo, (1.33*e2)**(1/3))*mu if cap else lo*mu
def isolated(s, al, b, cap):
    """largest erfc(nu/sqrt2) Mc/mu among halos that make a critical star before 2/(3 alpha); mass share in holes per logarithmic step of halo mass"""
    best = (0., None); T = 2/3/al
    for mu in np.geomspace(1.01*MUC, s.mu1*1e6, 160):
        ok = lambda nu: star(h := s.halo(mu, nu), mu, T-2/3/h[0], b, cap) >= MUC
        if not ok(40.): continue
        lo, hi = .3, 40.
        for _ in range(40): a = .5*(lo+hi); (lo, hi) = (lo, a) if ok(a) else (a, hi)
        q = erfc(hi/math.sqrt(2))
        if q*MUC/mu > best[0]: best = (q*MUC/mu, dict(nu=hi, halo_over_Mc=mu/MUC, halo_share=q, h=s.halo(mu, hi)))
    return best
def mergers(s, al, m, gain):
    """stars grow in first halos of height nu1 up to the energy limit times x, sit in a host of N first halos, sink with their halo (time (1/12) N/ln N R/v) and merge. Decay in the star: 0.3 sqrt(g) Gamma while it grows, and at the critical mass during one sinking time"""
    y = math.sqrt(8*math.pi*al/.866); gc = lambda mu: y*2*(mu/2.062)**2*MP/m; best = (0., None)
    for nu1 in (1., 2., 3.):
        h1 = s.halo(s.mu1, nu1); tg = tgr(h1); E = 1.33*.5*s.mu1*h1[2]**2
        for x in (.05, .1, .2, .4, .8):
            m1 = (x*E/GAM)**(1/3); t1 = 2/3/h1[0]+tg*(1+x*1.33)**3; N = (MUC/m1)**(3 if gain == 0 else 1/(1+math.log2(.7)))
            if .3*math.sqrt(gc(m1))*al*t1 > 1: continue
            for nu in (1., 1.5, 2., 3., 4., 5., 6.):
                H = s.halo(N*s.mu1, nu); ts = N/12/max(math.log(N), 1)*H[1]/H[2]; t = max(t1, 2/3/H[0])+ts
                if .3*math.sqrt(gc(MUC))*al*2*H[1]/H[2] > 1 or t > 2/3/al: continue          # last merger lasts about a crossing time of the host
                q = erfc(nu/math.sqrt(2))*erfc(nu1/math.sqrt(2))*MUC/(N*s.mu1)
                if q > best[0]: best = (q, dict(nu1=nu1, nu=nu, N=N, star=m1/MUC, t_Gamma=t*al, sink_Gamma=ts*al))
    return best
def hole(h, mu, al, tstart=0.):
    """mass that the hole of mass Mc can take from its halo before the decay: full loss cone at the mean density, and the supply by relaxation (share 1/ln of the halo per relaxation time 0.047(R/v)(mvR)^3/ln)"""
    H, R, v, z, tau = h; T = 2/3/al-tstart; full = 12*MUC*v/R**2*T; rel = T/(tau*max(math.log(R*v/4/MUC), 1.)); return full, rel, MUC*min(math.exp(min(full, 50)), 1+rel*mu/MUC, mu/MUC)
if __name__ == "__main__":
    D = json.load(open("../E3_stars/p1_map.json")); P = json.load(open("../E3_stars/p2_merge.json")); out = []; f = lambda o: {k: (f(v) if isinstance(v, dict) else float("%.3g" % v) if isinstance(v, float) else v) for k, v in o.items() if k != "h"}
    for r, p in zip(D, P):
        m, al = r["m_GeV"], r["alpha"]; s = near(m); M = CRIT/m; T = Tdec(m, al); l = lim(M, T); a = isolated(s, al, .03, False); c = isolated(s, al, .03, True); g1, d1 = mergers(s, al, m, 0); g2, d2 = mergers(s, al, m, 1); o = dict(m_GeV=m, alpha=al, M_g=M, T_dec=T, limit=l, limit_builder=r["share_limit"], isolated_law=a[0], isolated_law_energy_cap=c[0], isolated_builder_high=r["high"], merger=g1, merger_70=g2, merger_d=d1, merger_builder=p["central"], efficiency_needed=l/g1 if g1 else None)
        for nm, q in (("law", a), ("cap", c)):
            if q[1]:
                full, rel, Mf = hole(q[1]["h"], q[1]["halo_over_Mc"]*MUC, al); w = [(q[0]*k)/lim(M*k, T) for k in np.geomspace(1, Mf/MUC, 40)]; o["hole_"+nm] = dict(nu=q[1]["nu"], halo_over_Mc=q[1]["halo_over_Mc"], full_cone_efolds=full, relaxation_times=rel, hole_growth=Mf/MUC, excess_without_growth=w[0], excess_with_growth=max(w))
        h1 = s.halo(s.mu1); full, rel, Mf = hole(h1, s.mu1, al); ks = np.geomspace(1, Mf/MUC, 60); o["hole_first_halo"] = dict(relaxation_times=rel, hole_growth=Mf/MUC, strictest_share_limit_for_seed=min(lim(M*k, T)/k for k in ks)); out.append(o); print(json.dumps(f(o)), flush=True)
    json.dump(out, open("v4_shares.json", "w"), indent=0, default=float)
