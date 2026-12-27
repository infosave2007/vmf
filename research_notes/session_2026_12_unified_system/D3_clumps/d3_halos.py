"""Nonlinear structure at the nine points from the linear spectra: collapse epochs, masses, radii, amplitudes in clumps, solitons."""
from dlib import *
def sp():
    """ground state of Schroedinger-Poisson, chi(0)=1, units m=1, 4 pi G=1 in the density: chi''+2chi'/r=2(V-E)chi, V''+2V'/r=chi^2; real field amplitude delta(0)=2 lam^2 M_Pl, M=8 pi mu lam M_Pl^2/m, radii /(lam m)"""
    def sh(E, full=False, rm=14.):
        ev = lambda r, y: y[0]*(1 if y[0] < 2 else 0); e2 = lambda r, y: y[1]; r = solve_ivp(lambda r, y: [y[1], 2*(y[2]-E)*y[0]-2*y[1]/r, y[3], y[0]**2-2*y[3]/r], (1e-6, rm), [1., 0., 0., 0.], rtol=1e-11, atol=1e-14, dense_output=full, events=[lambda r, y: y[0]-1e-7, lambda r, y: y[0]-1.5]); return r
    lo, hi = .3, 1.2                                          # E with V(0)=0: node if too large
    for _ in range(60):
        E = (lo+hi)/2; r = sh(E); node = len(r.t_events[0]) > 0
        if node: hi = E
        else: lo = E
    r = sh(lo, True); x = np.linspace(1e-6, 7., 20001); y = r.sol(x)[0]; j = np.argmax((np.gradient(y, x) > 0) & (x > .5)) or len(x); x, y = x[:j], y[:j]; mu = np.trapezoid(y*y*x*x, x); half = np.interp(-.5, -y*y, x); cm = np.concatenate([[0], np.cumsum((y[1:]**2*x[1:]**2+y[:-1]**2*x[:-1]**2)/2*np.diff(x))])/mu
    gs = math.sqrt(np.trapezoid(y*y*x**4, x)/mu*2/3)        # Gaussian width of the amplitude with the same <r^2>
    return dict(mu=float(mu), r_half_density=float(half), r_half_mass=float(np.interp(.5, cm, x)), gauss_R=float(gs), core_mass_share=float(np.interp(half, x, cm)))
SP_ = sp(); LAMC = .633/SP_["mu"]                       # largest stable star: M=0.633/(G m)
def load(m, lab): return pickle.load(open(os.path.join(W, "l_%g_%s.pkl" % (m, lab)), "rb"))
def sigma(L, M, j):
    """rms top-hat contrast for mass M at epoch j; M in M_Pl^2-units mass (rho a^3)"""
    rc = L["rho"][j]*L["Oc"][j]*math.exp(3*L["N"][j]); R = (3*M/4/math.pi/rc)**(1/3); kk = np.geomspace(L["k"][0], L["k"][-1], 1500); D = np.exp(np.interp(np.log(kk), np.log(L["k"]), np.log(np.abs(L["D"][:, j])+1e-300))); x = np.outer(np.atleast_1d(R), kk); w = np.where(x < 1e-2, 1-x*x/10, 3*(np.sin(x)-x*np.cos(x))/np.maximum(x, 1e-9)**3); return np.sqrt(np.trapezoid((D*w)**2, np.log(kk), axis=1))
def gram(M): return M*MPL**2/UN*GEVG            # M in M_Pl^2/unit of mass
def coupling(al, MN=.25): beta = math.sqrt(1-4*MN*MN); return math.sqrt(8*math.pi*al/beta)
def halo(L, M, j, D=178.):
    rho = L["rho"][j]*L["Oc"][j]*D; R = (3*M/4/math.pi/rho)**(1/3); v2 = M/8/math.pi/R; return rho, R, math.sqrt(v2)
def soliton(L, Mh, j):
    H, m = L["H"][j], L["m"]; Mmin = 375**-.25*32*math.pi*178**.25*3*H**.5*m**-1.5; Mc = Mmin/4*(Mh/Mmin)**(1/3); tot = min(Mc/SP_["core_mass_share"], .9*Mh); lam = tot*m/8/math.pi/SP_["mu"]; return dict(M=tot, share=tot/Mh, Mmin=Mmin, lam=lam, delta0=2*lam**2, mR=SP_["gauss_R"]/lam)
def point(m, lab, al):
    L = load(m, lab); y = coupling(al); jn = len(L["N"]); rcom = L["rho"]*L["Oc"]*np.exp(3*L["N"]); MJ = 4*math.pi/3*rcom[jn//4]*(math.pi/L["ko"])**3; Ms = MJ*np.geomspace(1e-5, 1e22, 160)
    S = np.array([sigma(L, Ms, j) for j in range(0, jn, 4)]); js = np.arange(0, jn, 4); pk = S.max(1); j1 = js[np.argmax(pk > 1.686)]; q = S[np.argmax(pk > 1.686)]; Mhm = Ms[np.where(q > .5*q.max())[0][-1]]          # first clumps: mass where sigma has dropped to half of the plateau
    dom = np.argmax(L["Oc"] > .5); t = lambda j: 2/3/L["H"][j]; out = dict(m=m, m_GeV=m*UN, label=lab, alpha=al, y=y, N_osc_to_dom=float(L["N"][dom]-L["N"][0]), dom_efolds=float(L["N"][-1]-L["N"][dom]), efolds_dom_to_first_clumps=float(L["N"][j1]-L["N"][dom]), efolds_first_clumps_to_decay=float(L["N"][-1]-L["N"][j1]))
    gens = []
    for d in np.concatenate([[0], np.arange(1, 40, 1.)]):
        j = np.argmin(abs(L["N"]-L["N"][j1]-d)) if d else j1
        if d and L["N"][j1]+d > L["N"][-1]: break
        s = sigma(L, Ms, j); ok = np.where(s > 1.686)[0]
        if not len(ok): continue
        M = Mhm if d == 0 else Ms[ok[-1]]; rho, R, v = halo(L, M, j); g = y*math.sqrt(2*rho)/m/m*MPL/UN; so = soliton(L, M, j)
        gens.append(dict(efold=float(d), N=float(L["N"][j]), H_over_m=float(L["H"][j]/m), M_g=gram(M), M_over_hubble=float(M*L["H"][j]/4/math.pi), R_m=float(R*m), v=v, mvR=float(m*v*R), y_delta_over_m=g, yR_delta=g*R*m, collapsed_share=float(math.erfc(1.686/math.sqrt(2)/s[0])) , rho_over_mean_at_decay=float(rho/L["rho"][-1]/L["Oc"][-1]), sol_share=so["share"], sol_M_g=gram(so["M"]), sol_v=so["lam"], sol_g=y*so["delta0"]/m*MPL/UN, sol_mR=so["mR"], sol_M_over_crit=so["lam"]/LAMC, relax_time_over_t=float((lambda tcr, l: .05*tcr*(m*v*R/2/math.pi)**3/max(math.log(m*v*R), 1))(R/v, 0)/t(j))))
    out["generations"] = gens; out["sigma_linear_end"] = float(pk[-1]); H = L["H"][-1]; out["decay"] = dict(H_GeV=H*UN, t_s=GEVS*2/3/(H*UN), hubble_mass_g=gram(4*math.pi/H), k_hubble_per_Mpc=float(H*math.exp(L["N"][-1])/L["Mpc"]))
    return out
if __name__ == "__main__":
    print(SP_, LAMC); O = [point(*p) for p in PTS]; json.dump(dict(soliton=SP_, points=O), open(os.path.join(D3, "d3_halos.json"), "w"), indent=0, default=float)
    for o in O:
        print("\nm=%.3g GeV %s al=%.3g y=%.3g" % (o["m_GeV"], o["label"], o["alpha"], o["y"]), {k: round(v, 2) for k, v in o.items() if k.startswith("ef") or k.startswith("dom") or k.startswith("N_")}, "slin %.3g" % o["sigma_linear_end"], o["decay"])
        for g in o["generations"]:
            if g["efold"] in (0, 1, 2, 3, 5, 8, 12, 16, 20, 24): print("  ", {k: float("%.3g" % v) for k, v in g.items()})
