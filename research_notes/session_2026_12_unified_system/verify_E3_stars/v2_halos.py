"""Own first halos and mass of the halo whose energy is enough for a critical star. Input: linear tables of block D4 only. Units G m M, 1/m."""
import os, json, math, pickle, numpy as np
CL = os.path.join(os.environ["UNI_SCRATCH"], "work_d_joint", "clumps"); GAM = .0542; MUC = .633; DC = 1.686; MP = 2.435e18; GEVG = 1.7827e-24
TAB = {2.: "l_1e-14_a4e-21", 60.: "l_3e-13_a1e-20", 200.: "l_1e-12_a1e-20", 800.: "l_4e-12_a1e-20"}
W3 = lambda x: np.where(x < .02, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-12)**3)
class Lin:
    def __init__(s, mG):
        L = pickle.load(open(os.path.join(CL, TAB[mG]+".pkl"), "rb")); m, N, k = L["m"], np.array(L["N"]), np.array(L["k"]); s.mG = mG; D = np.abs(np.array(L["D"])); dom = np.where(np.array(L["Oc"]) > .9999)[0]
        cm = np.array(L["rho"])*np.array(L["Oc"])*np.exp(3*N); s.rc = float(np.median(cm[dom])); lk = np.log(k); q = np.linspace(lk[0], lk[-1], 6000)
        # epoch with a flat plateau: use the time when growth is linear in a, checked by two epochs
        j = dom[np.argmin(abs(N[dom]-(N[dom[0]]+13)))]; s.H = L["H"][j]/m; d = np.exp(np.interp(q, lk, np.log(D[:, j]+1e-300))); s.R = np.geomspace(.03/math.exp(q[-1])*10, .25/k[0], 220); s.sig = np.array([math.sqrt(np.trapezoid((d*W3(r*np.exp(q)))**2, q)) for r in s.R]); s.mu = 4*math.pi/3*s.rc*s.R**3/(8*math.pi)*m; j2 = dom[np.argmin(abs(N[dom]-(N[dom[0]]+16)))]; s.lin = float(np.median(D[:, j2]/D[:, j])/(L["H"][j]/L["H"][j2])**(2/3))
        p = s.sig.max(); s.H1 = s.H*(p/DC)**1.5; i = np.where(s.sig > .5*p)[0][-1]; f = (s.sig[i]-.5*p)/(s.sig[i]-s.sig[i+1]); s.mu1 = math.exp(math.log(s.mu[i])+f*math.log(s.mu[i+1]/s.mu[i])); s.S = lambda mu: np.interp(np.log(mu), np.log(s.mu), s.sig/p*DC)
    def halo(s, mu, nu=1.):
        H = s.H1*(nu*s.S(mu)/DC)**1.5; rho = 178*3*H*H; R = (6*mu/rho)**(1/3); v = math.sqrt(mu/R); z = R*v; return float(H), R, v, z, .047*R/v*z**3/math.log(z)
    def star(s, mu, nu=1., F=1.33): H, R, v, z, t = s.halo(mu, nu); return (F*.5*mu*v*v/GAM)**(1/3)/MUC
if __name__ == "__main__":
    out = []
    for g in TAB:
        s = Lin(g); H, R, v, z, tau = s.halo(s.mu1); x = np.geomspace(s.mu1, s.mu1*1e4, 4000); m = np.array([s.star(a) for a in x]); need = float(x[np.argmax(m >= 1)]/s.mu1) if (m >= 1).any() else None; H2, R2, v2, z2, tau2 = s.halo(need*s.mu1) if need else (0,)*5
        out.append(dict(m_GeV=g, growth_check=s.lin, H1=H, mass_over_critical=s.mu1/MUC, v=v, mvR=z, tau_over_t=tau*1.5*H, tau_b003_over_t=tau*1.5*H*.03/.7, star_energy_limited=s.star(s.mu1), mass_needed_real_density=need, mass_needed_same_v=s.star(s.mu1)**-3, sigma_ratio_at_needed=float(s.S(need*s.mu1)/s.S(s.mu1)), tau_over_t_needed=tau2*1.5*H2, sigma_ratio_1800=float(s.S(1800*s.mu1)/s.S(s.mu1))))
        print({a: float("%.3g" % b) for a, b in out[-1].items()})
    json.dump(out, open("v2_halos.json", "w"), indent=0)
