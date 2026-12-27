"""V4. Stars of chi, own functions. Laws taken over: growth (1+x^3/eps^2)^3 (1-x)^-5 = t/t_gr with b=0.03 (arXiv:2611.30321 eq. 2, 3), star energy -0.0542 mu^3, critical mass 0.633. Friction time: 1.17 N/ln N R/v for sinking from the edge (textbook formula for an isothermal host, from memory) or 1/12 as in E3/E4."""
from vlib import *
GA = .0542; _A = np.array([(9.5, -18.8), (9.95, -19.2), (10.1, -22), (10.4, -23.8), (11.5, -23.9), (11.8, -23.5), (12.1, -23.7), (12.6, -23.2), (13.1, -22.9), (13.2, -24.5), (13.4, -28.5)]); _B = np.array([(8.95, -17.), (9.2, -18.4), (9.8, -18.9), (9.9, -18.), (10., -21.), (10.2, -22.8), (10.4, -23.8), (11.5, -23.9), (11.8, -23.5), (12.1, -23.7), (12.5, -23.4), (13.05, -23.), (13.15, -24.5), (13.4, -28.8)]); _C = np.array([(14.38, -26.2), (14.65, -27.4), (14.7, -28.), (14.75, -25.5), (15., -24.2), (15.5, -22.2), (16., -20.5), (16.5, -19.), (17., -17.3), (17.3, -17.)])
def share_limit(Mg, T, strict):
    """allowed share of the matter at the decay: beta'/7.06e-18 (M/1e15)^-1/2 = Omega; rho/s = Omega rho_c/s_0 with h=0.67; matter has rho/s = 3T/4"""
    l = np.log10(np.atleast_1d(np.asarray(Mg, float))); a, b = np.interp(l, *_A.T), np.interp(l, *_B.T); e = np.minimum(a, b) if strict else np.maximum(a, b); e = np.where(l < 13.4, e, np.where(l < 14.38, math.log10(3e-30)+3.1*(l-13), np.interp(l, *_C.T))); return 10**e/7.06e-18*10**(-.5*(l-15))*1.0537e-5*.67**2/2891/(.75*T)
def grams(mu, m): return mu*8*math.pi*MP*MP/m*1.78266e-24
def tgr(mu, h, b): R, v = size(mu, h); z = R*v; return b*4*math.sqrt(2)/27/math.pi*R/v*z**3/np.log(z), v
def isolated(h, al, b=.03, cap=False, q=0.):
    """arrays over halo mass: share of matter in halos that make a critical star before the decay, smallest height nu"""
    m = h.m; T = 2/3/al; g = yy(al)*2*(MUC/2.062)**2*MP/m; dec = max(1., q*math.sqrt(g))*al if q else 0.; x = np.linspace(math.log(1.03*MUC/h.mu1), 15, 90); mu = h.mu1*np.exp(x); s = MUC/mu; nu = np.geomspace(.3, 60, 500); X, NN = np.meshgrid(x, nu, indexing="ij"); M, Sg = h.mu1*np.exp(X), MUC/(h.mu1*np.exp(X)); hc = h.coll(X, NN); tg, v = tgr(M, hc, b); e2 = v*v/(2*GA*M*M); w = Sg**3/e2; t = tg*(1+w)**3*(1-Sg)**-5; rate = 1/(t*(9*w/(1+w)+5*Sg/(1-Sg))); ok = (t+2/3/hc < T) & (rate > dec) & ((w < 1.33) | (not cap)); i = np.where(ok.any(1), ok.argmax(1), -1); f = np.where(i >= 0, erfc(nu[np.maximum(i, 0)]/math.sqrt(2)), 0.); return mu, f*s
def iso_excess(h, al, strict=True, grow=True, **k):
    mu, f = isolated(h, al, **k); T = Tdec(h.m, al); e = 0.
    for a, z in zip(mu, f):
        if z > 0: r = np.geomspace(1, max(a/MUC, 1.0001), 30) if grow else np.ones(1); e = max(e, float((z*r/share_limit(grams(MUC*r, h.m), T, strict)).max()))
    return e
def alone(h, x, H1, H2, big=math.log(3.)):
    """extended Press-Schechter: a halo of ln mass x at H1 is still below e^big times its mass at H2"""
    a, b = float(h.S(x))**2, float(h.S(x+big))**2; w1, w2 = DC*(H1/h.H1)**(2/3), DC*(H2/h.H1)**(2/3)
    if w2 >= w1: return 1.
    s = b+(a-b)*(1-np.geomspace(1e-9, 1, 1500)[::-1]); s = s[(s < a) & (s > b)]; p = (a/(s*(a-s)))**1.5*w2*(w1-w2)/w1/math.sqrt(2*math.pi)*np.exp(-(w2*a-w1*s)**2/(2*a*s*(a-s))); return float(min(1., max(0., np.trapezoid(p, s))))
def merged(h, al, fr=1.17, b=.7, q=.3, loss=.35, base=.1, timing=True, info=False):
    """best share of matter in critical stars made by mergers of stars of the first halos; energies of the stars add"""
    m = h.m; T = 2/3/al; dec = lambda mu: max(1., q*math.sqrt(yy(al)*2*(mu/2.062)**2*MP/m))*al; best = (0., None)
    for n1 in (1., 1.5, 2., 3.):
        h1 = float(h.coll(0., n1)); tg, v = tgr(h.mu1, h1, b); E = 1.33*.5*h.mu1*v*v
        for f in (.01, .03, .1, .3, .8):
            m1 = min((f*E/GA)**(1/3), MUC); ts = 2/3/h1+tg*(1+1.33*f)**3; need = (MUC/m1)**3
            if ts > T or dec(m1)*ts > 1: continue
            sv = min(1., base*math.exp(-loss*max(2/3*math.log(1.5*ts*h1)-2, 0)))
            for lN in np.linspace(math.log(max(need/sv, 10)), math.log(max(need/sv, 10))+12, 13):
                N = math.exp(lN)
                for nu in (1., 1.5, 2., 2.5, 3., 4., 5., 6., 7.):
                    hh = float(h.coll(lN, nu)); R, vv = size(N*h.mu1, hh); tf = fr*N/lN*R/vv; t = 2/3/hh+tf
                    if hh > 1.5*h1 or t > T: continue
                    if timing and t < ts: continue
                    if not timing: t = max(t, ts+tf)
                    if t > T or dec(MUC)*min(tf, t) > 1: continue
                    z = float(erfc(nu/math.sqrt(2))*erfc(n1/math.sqrt(2)))*alone(h, lN, hh, 2/3/t)*MUC/(N*h.mu1)
                    if z > best[0]: best = (z, dict(nu1=n1, nu=nu, stars=need, survivors=sv, host=N, star=m1/MUC, t_star=ts/T, t=t/T))
    return best if info else best[0]
def direct(h, al): T = Tdec(h.m, al); return .0556*h.sH**5/float(share_limit(np.geomspace(grams(MUC, h.m), 1e17, 200), T, True).min())
