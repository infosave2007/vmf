"""Share of matter in stars that reach the critical mass before chi decays, isolated-halo channel. Units: mass mu=G M m, lengths 1/m, time 1/m.
Linear spectra: block D4 (with phi quanta) for 2, 60, 200, 800 GeV; other masses by interpolation in ln m of the three numbers of the first halos (shape from the nearest table).
Halo: comoving mass M, height nu, collapse at nu sigma(M,t)=1.686, density 178, star energy = x_E(t/(slow*tau)) F(c) mu v^2/2 with x_E from k2_halo.json, tau=0.047 (R/v)(R m v)^3/ln.
Star decays with rate q sqrt(y delta/m) Gamma (free resonant production, q=0.3 from the Landau-Zener count below); growth must win at the critical mass."""
import os, sys, json, math, pickle, numpy as np
from scipy.special import erfc
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); CL = os.path.join(os.environ["UNI_SCRATCH"], "work_d_joint", "clumps"); MP = 2.435e18; GEVG = 1.7827e-24; GEVS = 6.582e-25; MUC = .633; DC = 1.686
TAB = {2.: "l_1e-14_a4e-21", 60.: "l_3e-13_a1e-20", 200.: "l_1e-12_a1e-20", 800.: "l_4e-12_a1e-20"}
def load(f):
    """sigma(ln M) at a reference epoch deep in the matter era; time law"""
    L = pickle.load(open(os.path.join(CL, f+".pkl"), "rb")); m = L["m"]; i = np.argmin(abs(L["Oc"]-.99999)) if 0 else int(np.argmax(L["Oc"] > .5)); j = np.argmin(abs(L["N"]-(L["N"][i]+12))); H = L["H"][j]/m; rc = L["rho"][j]*L["Oc"][j]*math.exp(3*L["N"][j]); k = np.geomspace(L["k"][0], L["k"][-1], 3000); D = np.exp(np.interp(np.log(k), np.log(L["k"]), np.log(abs(L["D"][:, j])+1e-300))); R = np.geomspace(.02/L["ko"], .3/L["k"][0], 260); x = np.outer(R, k); w = np.where(x < 1e-2, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-9)**3); s = np.sqrt(np.trapezoid((D*w)**2, np.log(k), axis=1)); M = 4*math.pi/3*rc*R**3; mu = M/8/math.pi*m          # M in M_Pl^2 per unit mass; mu=G M m
    return dict(H=H, lmu=np.log(mu), s=s)
class Mod:
    def __init__(s, mG):
        g = sorted(TAB); s.mG = mG; s.T = load(TAB[min(g, key=lambda q: abs(math.log(q/mG)))]) if len(sys.argv) >= 0 else None; T = {q: load(TAB[q]) for q in g}; a = [(math.log(q), math.log(T[q]["H"]/T[q]["s"].max()**1.5), T[q]) for q in g]; s.tn = None
        # epoch where the plateau reaches 1.686 and mass where sigma is half of the plateau, both interpolated in ln m
        def two(t): p = t["s"].max(); H1 = t["H"]*(p/DC)**1.5; i = np.where(t["s"] > .5*p)[0][-1]; return math.log(H1), t["lmu"][i]
        P = np.array([two(T[q]) for q in g]); X = np.log(g); f = lambda i: float(np.interp(math.log(mG), X, P[:, i])) if mG <= g[-1] else float(P[-1, i]+(P[-1, i]-P[-2, i])/(X[-1]-X[-2])*(math.log(mG)-X[-1])); s.H1 = math.exp(f(0)); lm1 = f(1); h1, l1 = two(s.T); s.lmu = s.T["lmu"]-l1+lm1; s.sig = s.T["s"]*DC/s.T["s"].max(); s.mu1 = math.exp(lm1)          # sigma at the epoch H=H1
    def S(s, mu): return np.interp(np.log(mu), s.lmu, s.sig)          # grows as H^(-2/3)
    def halo(s, mu, nu): H = s.H1*(nu*s.S(mu)/DC)**1.5; rho = 178*3*H*H; R = (mu*8*math.pi*3/4/math.pi/rho)**(1/3); v = np.sqrt(mu/R); z = R*v; tau = .047*R/v*z**3/np.log(z); return H, R, v, z, tau
    def iso(s, mu, H, Hb, big=3.):
        """probability that a halo of mass mu that exists at H is not inside a halo heavier than big*mu at Hb (extended Press-Schechter)"""
        S1, S0 = s.S(mu)**2, float(s.S(big*mu))**2; w1, w2 = DC*(H/s.H1)**(2/3), DC*(Hb/s.H1)**(2/3)
        if w2 >= w1*(1-1e-9): return 1.
        u = np.linspace(1e-6, 1-1e-6, 4000); S2 = S0+(S1-S0)*u**2 if S1 > S0*(1+1e-9) else None
        if S2 is None: return w2/w1
        p = (S1/(S2*(S1-S2)))**1.5*w2*(w1-w2)/w1/math.sqrt(2*math.pi)*np.exp(-(w2*S1-w1*S2)**2/(2*S1*S2*(S1-S2))); return float(min(1., np.trapezoid(p, S2)))          # first crossing at S2 between S(big mu) and S(mu)
K2 = json.load(open(os.path.join(HERE, "k2_halo.json"))); XE = {o["c"]: (np.log(o["t_over_tau"]), np.log(np.minimum(np.maximum.accumulate(np.nan_to_num(np.array(o["x_E"], float), nan=0.)), 1.)), o["E0_over_half_Mv2"]) for o in K2 if o["R"] == 1400 and o["direct"] == 0 and o["seed"] == 2}
def beta_lim(M):
    """beta' limit: formula (28) of 2002.12778 from 2.5e13 g, below it figure 5 (BBN) read by eye"""
    if M > 2.5e13: return 3e-30*(M/1e13)**3.1
    return 10**np.interp(math.log10(M), [9.5, 9.95, 10.1, 10.4, 11, 11.5, 11.8, 12.1, 12.6, 13.1, 13.2, 13.4], [-18.8, -19.2, -22, -23.8, -23.8, -23.9, -23.5, -23.7, -23.2, -22.9, -24.5, -28.5])
def limit(mG, al):
    """allowed share of matter in black holes at the decay: rho_BH/s = Omega 1.64e-9 GeV with beta'=7.06e-18 Omega (M/1e15 g)^0.5; share = rho_BH/(0.75 s T)"""
    M = MUC*8*math.pi*MP*MP/mG*GEVG; T = Tdec(mG, al); return M, beta_lim(M), beta_lim(M)/7.06e-18*(M/1e15)**-.5*3.64e-9*.67**2/(.75*T), T
def Tdec(mG, al): G = al*mG; g = 10.75 if math.sqrt(G*MP) < .2 else 60; return (90/math.pi**2/g)**.25*math.sqrt(G*MP/2)*(1/1.)**.5/1.0          # Gamma=2H
def reach(M, al, mu, nu, c, slow, q, Ec, tlast=1.):
    """time (in 1/m) when the star of the halo reaches the critical mass and the decay inside the star is slower than the growth; None if never before the decay"""
    H, R, v, z, tau = M.halo(mu, nu); lt, lx, F = XE[c]; need = Ec/(F*.5*mu*v*v)
    if need >= 1 or mu < 3*MUC: return None
    x = np.interp(math.log(need), lx, lt); t = 2/3/H+math.exp(x)*slow*tau; sl = max((np.interp(x+.7, lt, lx)-np.interp(x-.7, lt, lx))/1.4/3, 1e-4); y = math.sqrt(8*math.pi*al/.87); g = y*2*(MUC/2.062)**2*MP/M.mG; rate = max(q*math.sqrt(g), 1.)*al; tc = min(sl/rate, 2/3/al*tlast) if q > 0 else 2/3/al*tlast; return t if t < tc else None
def share(M, al, c, slow, q, Ec, surv):
    best = (0., None)
    for mu in np.geomspace(3*MUC, M.mu1*1e6, 90):
        f = lambda nu: reach(M, al, mu, nu, c, slow, q, Ec) is not None
        if not f(25.): continue
        lo, hi = .3, 25.
        if f(lo): hi = lo
        else:
            for _ in range(30): a = (lo+hi)/2; (lo, hi) = (lo, a) if f(a) else (a, hi)
        nu = hi; t = reach(M, al, mu, nu, c, slow, q, Ec); H = M.halo(mu, nu)[0]; P = 1. if surv == "all" else M.iso(mu, H, 2/3/t); z = erfc(nu/math.sqrt(2))*P*MUC/mu
        if z > best[0]: best = (z, dict(mu_over_first=mu/M.mu1, nu=nu, P_unmerged=P, t_over_decay=t*1.5*al, star_share=MUC/mu, z=M.halo(mu, nu)[3], v=float(M.halo(mu, nu)[2]), t_over_tau=(t-2/3/H)/M.halo(mu, nu)[4]))
    return best
if __name__ == "__main__":
    out = []; F = lambda x: float("%.3g" % x)
    for mG in (2., 7.2, 26., 60., 200., 800., 2000., 6600.):
        M = Mod(mG); H, R, v, z, tau = M.halo(M.mu1, 1.); print("m=%g GeV first halo: H/m %.3g mu %.2f (M/Mc %.1f) R %.3g v %.4f z %.0f tau/t %.3g sigma ratio at 1e3,1e6 mu1: %.2f %.2f" % (mG, H, M.mu1, M.mu1/MUC, R, v, z, tau*1.5*H, M.S(M.mu1*1e3)/M.S(M.mu1), M.S(M.mu1*1e6)/M.S(M.mu1)))
        for al in np.unique(np.concatenate([[2.5e-23], np.geomspace(2.5e-23, 1.7e-20*mG/2, int(round(math.log10(1.7e-20*mG/2/2.5e-23)))+1)])):
            Mb, b, zl, T = limit(mG, al); r = dict(m_GeV=mG, alpha=al, M_BH_g=Mb, T_dec_GeV=T, beta_prime_limit=b, share_limit=zl)
            for nm, a in (("low", (5, 40., 1., .02, "iso")), ("central", (10, 20., .3, .017, "iso")), ("high", (30, 1., .3, .0138, "all"))): s, d = share(M, al, *a); r[nm] = s; r[nm+"_halo"] = d
            out.append(r); 0 or print("  al %.2g M %.2g T %.3g limit %.2g | low %.2g %s | central %.2g %s | high %.2g %s" % (al, Mb, T, zl, r["low"], r["low_halo"] and (F(r["low_halo"]["nu"]), F(r["low_halo"]["mu_over_first"])), r["central"], r["central_halo"] and {k: F(x) for k, x in r["central_halo"].items()}, r["high"], r["high_halo"] and (F(r["high_halo"]["nu"]), F(r["high_halo"]["mu_over_first"]))), flush=True)
    json.dump(out, open(os.path.join(HERE, "p1_map.json"), "w"), indent=0, default=float)
