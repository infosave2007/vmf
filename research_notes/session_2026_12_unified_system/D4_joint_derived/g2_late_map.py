"""Item (10) on a grid of (m, alpha): excess of the late energy of first cusps over the limit at the published share (0.4 percent), fastest and slow rate, for several numbers of charged pions per GeV. First-halo data (H at collapse, R m, v) from g3_heavy.json (2 to 800 GeV, phi quanta included), power law in m."""
from g1_clumps import *
d = json.load(open(os.path.join(D4, "g1_clumps.json"))); PL_ = d["pion_limit_full"]; TP = np.array(PL_["t"]); PB = np.array(PL_["n"])*8.7e-11
LT = np.array([.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6, 1e12]); LEP = 2*np.array([1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12, 1e-13]); lt = lambda t, a, b: np.exp(np.interp(np.log(t), np.log(a), np.log(b))); GAM = (1e-6, .003, .01, .03, .1, .3, 1.)
_h = os.path.join(D4, "g3_heavy.json"); HV = json.load(open(_h))["points"] if os.path.exists(_h) else []
a0 = [(p["m_GeV"], p["generations"][0]["H_over_m"], p["generations"][0]["R_m"], p["generations"][0]["v"]) for p in (HV or H3)]; A = np.log(np.array(a0)); FT = [np.polyfit(A[:, 0], A[:, i], 1) for i in (1, 2, 3)]
def first(mG): return [exp(np.polyval(q, log(mG))) for q in FT]
fast = lambda g, X, R: min(max(1., sqrt(g)), 4/(4+X)+(11*g*g/R if g > 1 else 0.))
def late(mG, al, x=.25):
    """[fast, slow] excess for every GAM"""
    h, R, v = first(mG); g = sqrt(8*pi*al/bet(x)*356)*h*MP/mG*.05**-.75; R *= .05; v *= .05**.25; tG = GEVS/(al*mG); Trh = Tdec(mG/UNIT, al); l = np.linspace(0, 14, 1500); M = np.exp(-l); T = np.geomspace(.3, 1e6, 200); o = []
    for f in (0, 1):
        e = []
        for z in M: gg, RR, vv = g*z*z, R/z, v*z; X = gg*RR*min(1., gg/vv); e.append(1/(1+X) if f else fast(gg, X, RR))
        e = np.array(e); t = tG*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(l))]); q = lambda z: np.interp(np.log(z), np.log(t+1e-300), M, right=0.); inj = q(T)-q(3*T); o.append([float(np.max(.004*.75*Trh*inj/np.minimum(lt(T, LT, LEP), lt(T, TP, PB)/w))) for w in GAM])
    return o
HAD = np.array([1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14, 1.2e-14])
def worst(mG, al, x=.25):
    """no assumption on survival: every generation of halos and its cusps carry the whole energy, slow rate, hadronic curve; largest excess"""
    h, R, v0 = first(mG); tG = GEVS/(al*mG); Trh = Tdec(mG/UNIT, al); l = np.linspace(0, 14, 700); M = np.exp(-l); T = np.geomspace(.1, 1e6, 160); b = 0.
    for j in range(0, 26):
        H = h*exp(-1.5*j)
        if H*mG < al*mG: break
        v = v0*1.07**j; g = sqrt(8*pi*al/bet(x)*356)*H*MP/mG; r = v/H/9.434
        for G_, R_, V_ in ((g, r, v), (g*.05**-.75, .05*r, v*.05**.25)):
            gg, RR, vv = G_*M*M, R_/M, V_*M; X = gg*RR*np.minimum(1., gg/vv); e = 1/(1+X); t = tG*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(l))]); q = lambda z: np.interp(np.log(z), np.log(t+1e-300), M, right=0.); b = max(b, float(np.max(.75*Trh*(q(T)-q(3*T))/lt(T, LT, HAD))))
    return b
def star(mG, al, x=.25):
    """Bose star of an undisturbed first halo at H=Gamma over the critical mass; growth law eq. (8) of arXiv:2305.01005"""
    h, R, v = first(mG); e = SOL(mG); tau = h/al/RLX(mG); f = lambda q: 3*log(1+q**3/e[0]**2)-5*log(1-q)-log((tau+.1)/1.1)
    return e[1]*(brentq(f, 1e-9, .99)/e[0] if tau > 1.01 else 0.), tau
_g = [(p["m_GeV"], p["generations"][0]["sol_share"], p["generations"][0]["sol_M_over_crit"], p["generations"][0]["relax_time_over_t"]) for p in (HV or H3)]; _B = np.log(np.array(_g)); _P = [np.polyfit(_B[:, 0], _B[:, i], 1) for i in (1, 2, 3)]
SOL = lambda mG: [exp(np.polyval(_P[i], log(mG))) for i in (0, 1)]; RLX = lambda mG: exp(np.polyval(_P[2], log(mG)))
if __name__ == "__main__":
    ms = np.geomspace(1.2, 3000, 30); cs = np.geomspace(1e-6, .03, 40); E = [[late(m, c*m/MP) if c*m/MP*m > 4.6e-23 else None for c in cs] for m in ms]; save("g2_late.json", dict(m_GeV=ms, c=cs, gamma=GAM, first_halo_powers=[list(q) for q in FT], excess_fast_slow=E))
    save("g2_worst.json", dict(m_GeV=ms, c=cs, excess_no_survival_assumption=[[worst(m, c*m/MP) if c*m/MP*m > 4.6e-23 else None for c in cs] for m in ms], star_over_critical=[[star(m, c*m/MP)[0] if c*m/MP*m > 4.6e-23 else None for c in cs] for m in ms]))
    for i in range(0, 30, 3): print("%.3g" % ms[i], [("%.1e" % cs[j], "%.0e" % E[i][j][0][0], "%.0e" % E[i][j][0][3], "%.0e" % E[i][j][0][6], "%.0e" % E[i][j][1][6]) for j in range(0, 40, 3) if E[i][j]])
