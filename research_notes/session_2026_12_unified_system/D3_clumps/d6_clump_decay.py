"""Decay of clumps with the rates measured by d2_dirac/d2_kinetic, late energy release against nucleosynthesis, change of the global decay time, black holes, white noise."""
from dlib import *
from d3_halos import load, SP_
CN = 3.                                           # narrow resonance, slab: ratio=1/(1+CN X), X=gR for one coherent clump, X=g^2 R/v for random waves with g<v
def E(g, R, v=None, fast=1.):
    """rate in a spherical clump / perturbative width. Surface to volume 3 times larger than in the slab; fast multiplies the escape by a safety factor in favour of the decay"""
    X = g*R*(min(1., g/v) if v else 1.); a = 1/(1+CN*X/3/fast); b = 3*fast*.107*g*(1+math.log(1+R/math.sqrt(max(g, 1.))))/R if g > .3 else 0.; return min(max(1., math.sqrt(g)), a+b)
def tail(g, R, v, fast, n=4000):
    """clump loses mass and expands adiabatically: r~1/M, delta~M^2, v~M. Returns Gamma t and M/M0"""
    l = np.linspace(0, 12, n); M = np.exp(-l); e = np.array([E(g*x*x, R/x, v*x if v else None, fast) for x in M]); t = np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(l))]); return t, M
# arXiv:1709.01211, read off the figures by eye (m_X=0.03 TeV, the lowest shown). strong: Fig 12 upper left (quarks); weak: the weakest of e+e- and tau+tau- in Fig 13
LT = np.array([.3, 1., 10., 50., 100., 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e12]); STRONG = np.array([3e-8, 3e-10, 5e-11, 4e-11, 1e-12, 1e-14, 3e-15, 6e-15, 1e-14, 1.2e-14, 1.2e-14, 1.2e-14]); WEAK = np.array([1e-6, 1e-6, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12, 2e-13, 6e-14, 1e-13])
lim = lambda t, c: np.exp(np.interp(np.log(t), np.log(LT), np.log(c)))
def point(o):
    m, lab, al = o["m"], o["label"], o["alpha"]; Gam = al*m*UN; tG = GEVS/Gam; Trh = T_dec(m, al); G = o["generations"]; f0, last = G[0], G[-1]; out = dict(m_GeV=m*UN, label=lab, alpha=al, one_over_Gamma_s=tG, T_dec_GeV=Trh); cl = {}
    cl["star in first halos"] = dict(g=f0["sol_g"], R=f0["sol_mR"], v=None, share=.5*f0["collapsed_share"]*f0["sol_share"])
    cl["prompt cusp of first halos"] = dict(g=f0["y_delta_over_m"]*.05**-.75, R=f0["R_m"]*.05, v=f0["v"]*.05**.25, share=.5*.008)
    for q in G[:8]: cl["halo of generation %d" % q["efold"]] = dict(g=q["y_delta_over_m"], R=q["R_m"], v=q["v"], share=.05)
    rows = []
    for name, c in cl.items():
        r = dict(name=name, y_delta_over_m=c["g"], mR=c["R"], share_published_or_estimate=c["share"])
        for tag, fast, sh in (("central", 1., 1.), ("fast_and_conservative_share", 3., .01)):
            t, M = tail(c["g"], c["R"], c["v"], fast); ts = t*tG; j = np.argmax(M < .5); T = np.geomspace(.3, 1e12, 200); inj = np.interp(np.log(T), np.log(ts+1e-300), M)-np.interp(np.log(3*T), np.log(ts+1e-300), M); inj = np.where(T > ts[-1], 0, inj); Y = c["share"]*sh*.75*Trh*np.maximum(inj, 0)
            q1, q2 = Y/lim(T, WEAK), Y/lim(T, STRONG); r[tag] = dict(rate_ratio_start=E(c["g"], c["R"], c["v"], fast), half_life_s=float(ts[j]), half_life_Gamma=float(t[j]), margin_weak=float(q1.max()), margin_strong=float(q2.max()), t_of_max_s=float(T[np.argmax(q1)]), left_at_1s=float(np.interp(0., np.log(ts+1e-300), M)) if ts[-1] > 1 else 0.)
        rows.append(r)
    out["clumps"] = rows; best = lambda tag, k: max(r[tag][k] for r in rows); out["margin_central_weak"], out["margin_central_strong"], out["margin_conservative_weak"], out["margin_conservative_strong"] = [best(a, b) for a in ("central", "fast_and_conservative_share") for b in ("margin_weak", "margin_strong")]
    # ordinary halos at the moment of decay: how much slower they decay; share of mass in them from the Press-Schechter number
    e = E(last["y_delta_over_m"], last["R_m"], last["v"]); ef = E(last["y_delta_over_m"], last["R_m"], last["v"], 3.); s = last["collapsed_share"]
    # half-energy time of a mixture: s decays with rate e, 1-s with rate 1 (comoving mass)
    def half(e, s): return brentq(lambda t: s*math.exp(-e*t)+(1-s)*math.exp(-t)-.5, 0, 1e6)/math.log(2)
    # inner parts are denser: NFW-like c=5 halo, mass-weighted; use three shells
    def mix(fast, s):
        sh = [(.3, 10.), (.4, 1.), (.3, .3)]; es = [E(last["y_delta_over_m"]*math.sqrt(d), last["R_m"], last["v"], fast) for _, d in sh]; g = lambda t: s*sum(w*math.exp(-x*t) for (w, _), x in zip(sh, es))+(1-s)*math.exp(-t)-.5; return brentq(g, 0, 1e6)/math.log(2)
    out["global"] = dict(rate_ratio_mean_halo=e, rate_ratio_fast=ef, half_time_change_percent=100*(mix(1., .9)-1), half_time_change_percent_fast=100*(mix(3., .5)-1), y_delta_over_m_mean_halo=last["y_delta_over_m"])
    # smooth background blocking at H=Gamma, Landau-Zener passage by redshift
    dG = math.sqrt(6)*al*MPL; y = o["y"]; out["smooth_blocking_at_decay"] = math.pi*(y*dG)**2*.866/8/(Gam*m*UN)
    # black holes: rms contrast at horizon entry (k=aH) well inside the matter era
    L = load(m, lab); aH = np.exp(L["N"])*L["H"]; sH = []
    for j in range(len(L["N"])//4, len(L["N"])-20, 20): sH.append(np.exp(np.interp(math.log(aH[j]), np.log(L["k"]), np.log(np.abs(L["D"][:, j])))))
    sH = float(np.median(sH)); b5 = .05556*sH**5; spin = math.log10(1.921e-7)+2*math.log10(sH)-.1474*sH**(-2/3)/math.log(10); bl = 3e-30/7.06e-18*3.64e-9/(.75*Trh); out["black_holes"] = dict(sigma_horizon=sH, beta_no_spin=b5, log10_beta_with_spin=spin, first_halo_mass_g=f0["M_g"], critical_star_mass_g=.633*8*math.pi*MPL/(m*UN)*MPL*GEVG, allowed_share_at_reheating_for_1e13_1e14_g=bl, star_mass_over_critical=f0["sol_M_over_crit"])
    # white noise of clumps at l=2500, k=0.18/Mpc: every clump of the last generation released late, upper bound share^2
    k = .18*L["Mpc"]; rc = L["rho"]*L["Oc"]*np.exp(3*L["N"]); Mm = last["M_g"]/GEVG/MPL**2*UN; nn = float(rc[len(rc)//2])/Mm; out["white_noise_over_As"] = k**3/2/math.pi**2/nn/2.1e-9; out["k_nonlinear_over_k_l2500"] = (6*math.pi**2*nn)**(1/3)/k; out["k_hubble_decay_per_Mpc"] = o["decay"]["k_hubble_per_Mpc"]
    return out
if __name__ == "__main__":
    O = [point(o) for o in json.load(open(os.path.join(D3, "d3_halos.json")))["points"]]; json.dump(O, open(os.path.join(D3, "d6_clump_decay.json"), "w"), indent=0, default=float)
    f = lambda d: {k: float("%.3g" % v) if isinstance(v, float) else v for k, v in d.items()}
    for o in O:
        print("\n%.3g GeV %s 1/Gamma %.2g s T %.3g GeV | margins central %.2g/%.2g conservative %.2g/%.2g" % (o["m_GeV"], o["label"], o["one_over_Gamma_s"], o["T_dec_GeV"], o["margin_central_weak"], o["margin_central_strong"], o["margin_conservative_weak"], o["margin_conservative_strong"])); print("  global", f(o["global"]), "smooth blocking %.2g" % o["smooth_blocking_at_decay"]); print("  BH", f(o["black_holes"]), "noise %.2g kNL/k %.2g" % (o["white_noise_over_As"], o["k_nonlinear_over_k_l2500"]))
        for r in o["clumps"]: print("   %-28s g %.2g mR %.2g share %.1e" % (r["name"], r["y_delta_over_m"], r["mR"], r["share_published_or_estimate"]), *["E %.1e t1/2 %.2g s margins %.2g %.2g at %.2g s |" % (r[t]["rate_ratio_start"], r[t]["half_life_s"], r[t]["margin_weak"], r[t]["margin_strong"], r[t]["t_of_max_s"]) for t in ("central", "fast_and_conservative_share")])
