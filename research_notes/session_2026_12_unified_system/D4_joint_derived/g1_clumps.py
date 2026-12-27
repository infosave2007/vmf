"""Item (10). A: shift of the half-energy time for halos formed at H=Gamma (no survival assumed). B: own limit for injected charged pions without nucleons (small neutron-proton network), then the share of dense remnants that is allowed at the fastest rate the exclusion principle permits, against the published share (prompt cusps, 0.4 percent of the mass) and one percent of it."""
from c1_map import *
import hnl
H3 = json.load(open(os.path.join(ROOT, "D3_clumps", "d3_halos.json")))["points"]; GEVS = 6.582e-25
# ---- A
def X0(c, x, h=1., D=178.): return (8*pi*c/bet(x))*2*D*3*(h*c)**2/(h*c*sqrt(D/2))/1.            # g^2 R/v, c=alpha M_Pl/m, H=h Gamma
def half(ws, xs, s): return brentq(lambda t: s*sum(w*exp(-t/(1+q)) for w, q in zip(ws, xs))+(1-s)*exp(-t)-.5, 0, 1e9)/log(2)-1
def nfw(X, C=4., n=60): mu = lambda z: log(1+z)-z/(1+z); r = np.geomspace(1e-3, 1, n+1); m = np.array([mu(C*q) for q in r])/mu(C); w = np.diff(m); q = np.sqrt(r[1:]*r[:-1]); rho = C**3/3/mu(C)/(C*q*(1+C*q)**2); v = np.sqrt(np.array([mu(C*z) for z in q])/mu(C)/q); return w, X*rho*q/v
def c10(x, h=1., prof="uniform", lim=.1): return brentq(lambda c: (half([1.], [X0(c, x, h)], 1.) if prof == "uniform" else half(*nfw(X0(c, x, h)), .9))-lim, 1e-5, 1.)
# pions per GeV of energy released by delta, by flavour and M_N; above 1 GeV two pions per quark channel are assumed
def pions(M, f):
    p = hnl.parts(M, f); w = sum(p.values()); NP = {"rho0": 2, "omega": 1.8, "eta": .56, "eta'": 1.9, "phi": .35, "pi+": 1, "rho+": 1, "K+": .7}; s = 0.
    for k, v in p.items():
        a = k.split()[-1]; s += v*(NP.get(a, 0.) if M < 1 else 2. if hnl.isq(k) else 0.)+(v*.65 if "l tau" in k else 0.)
    return s/w
if __name__ == "__main__":
    out = {"half_time_edge_c=alpha_MPl_over_m": {"%s x=%g h=%g" % (p, x, h): c10(x, h, p) for p in ("uniform", "nfw90") for x in (.1, .25, .45) for h in (.67, 1., 2.7)}}; print(out)
    # ---- B: neutrons and protons
    Tt = lambda t: brentq(lambda T: log((.74 if T > .6 else 1.32 if T < .2 else .74+(1.32-.74)*(.6-T)/.4)/T**2/t), 1e-4, 100)      # MeV
    tg = np.geomspace(.02, 3e4, 700); Tg = np.array([Tt(t) for t in tg]); T_ = lambda t: np.interp(log(t), np.log(tg), Tg); nb = lambda T: 6.1e-10*(11/4 if False else 1.)*.2436*(T/1.97327e-11)**3        # per cm^3 (T in MeV, hbar c in MeV cm)
    lnp = lambda T: 255/879.4*(12+6*(1.293/T)+(1.293/T)**2)/(1.293/T)**5+1/879.4; lpn = lambda T: (lnp(T)-1/879.4)*exp(-min(1.293/T, 700))
    TD = 200.
    def Xn(tin, dx): r = solve_ivp(lambda u, X: [(-lnp(T_(exp(u)))*X[0]+lpn(T_(exp(u)))*(1-X[0]))*exp(u)], (log(tin), log(TD)), [dx], method="LSODA", rtol=1e-9, atol=1e-12); return r.y[0, -1]
    eq = lambda t: 1/(1+exp(1.293/T_(t))); base = solve_ivp(lambda u, X: [(-lnp(T_(exp(u)))*X[0]+lpn(T_(exp(u)))*(1-X[0]))*exp(u)], (log(.02), log(TD)), [eq(.02)], method="LSODA", rtol=1e-9, atol=1e-12, dense_output=True); X0n = lambda t: float(base.sol(log(t))[0]); print("Yp=", 2*X0n(TD))
    TP = np.geomspace(.1, 3e4, 45); lim = []
    for t in TP:
        T = T_(t); P = 2.6033e-8*nb(T)*4.5e-17                                       # one conversion per charged pion that stops; 1.5 mb times c
        if t < TD: x = X0n(t); d = P*.5*((1-x)-x)*1e-3; dy = 2*(Xn(t, x+d)-X0n(TD))/1e-3; n = .01/abs(dy)
        else: n = 3e-6/(P*.5)                                                        # neutrons made after 200 s end in deuterium: 3e-6 per proton (10 percent of D/H)
        lim.append(n)
    PI = {f: {str(M): pions(M, f) for M in (.55, .7, .85, .95, 1.2, 1.5, 1.8)} for f in FL}; print("charged pions per N", PI)
    out["pions_per_N"] = PI; YM = {}; best = {f: min(PI[f][k]/float(k) for k in PI[f]) for f in FL}; out["pions_per_GeV_smallest"] = best
    PB = np.array(lim)*8.7e-11; out["pion_limit_full"] = dict(t=TP, n=lim); out["pion_limit"] = [dict(t=t, pions_per_baryon=n) for t, n in zip(TP, lim)][::4]; print([("%.2g" % t, "%.2g" % y) for t, y in zip(TP, lim)][::4])
    # leptonic curve read by the checker of D3 from arXiv:1709.01211 (weaker of tau and e pairs, 30 GeV), doubled because about half of the energy of N goes to neutrinos; hadronic curve needs nucleons
    LT = np.array([.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6, 1e12]); LEP = 2*np.array([1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12, 1e-13]); HAD = np.array([1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14, 1.2e-14]); L = lambda c: (lambda t: np.exp(np.interp(np.log(t), np.log(LT), np.log(c))))
    pion = lambda t, g: np.exp(np.interp(np.log(t), np.log(TP), np.log(PB)))/max(g, 1e-30); CUR = {"leptonic": L(LEP), "hadronic (nucleons)": L(HAD)}
    for f in FL:
        for M in (.7, .9, 1.5): CUR["%s M_N=%g" % (f, M)] = (lambda g: (lambda t: np.minimum(L(LEP)(t), pion(t, g))))(pions(M, f)/M)
    def law(g, R, v):                                                                # fastest: every outgoing state filled once
        X = g*R*(min(1., g/v) if v else 1.); return min(max(1., sqrt(g)), 4/(4+X)+(11*g*g/R if g > 1 else 0.))
    def slow(g, R, v): X = g*R*(min(1., g/v) if v else 1.); return 1/(1+X)
    def allowed(g, R, v, tG, Trh, c, f):
        l = np.linspace(0, 14, 2500); M = np.exp(-l); e = np.array([f(g*x*x, R/x, v*x) for x in M]); t = tG*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(l))]); T = np.geomspace(.3, 1e6, 240); q = lambda z: np.interp(np.log(z), np.log(t+1e-300), M, right=0.); inj = q(T)-q(3*T); a = c(T)/(.75*Trh)/np.maximum(inj, 1e-300); i = int(np.argmin(a)); return float(a[i]), float(T[i])
    rows = []
    for p in H3:
        G = p["alpha"]*p["m_GeV"]; tG = GEVS/G; Trh = Tdec(p["m_GeV"]/UNIT, p["alpha"]); c = p["alpha"]/(p["m_GeV"]/UNIT*UPL); g0 = p["generations"][0]; ob = {"first cusps": (g0["y_delta_over_m"]*.05**-.75, .05*g0["R_m"], g0["v"]*.05**.25)}
        for q in p["generations"][:12]: ob["halo +%g" % q["efold"]] = (q["y_delta_over_m"], q["R_m"], q["v"])
        r = dict(m_GeV=p["m_GeV"], label=p["label"], alpha=p["alpha"], T_dec_GeV=Trh, c_over_edge=c/c10(.25), half_time_shift_percent=100*half([1.], [X0(c, .25)], 1.))
        for k, cu in CUR.items(): r[k] = dict(cusps=allowed(*ob["first cusps"], tG, Trh, cu, law)[0], cusps_slow=allowed(*ob["first cusps"], tG, Trh, cu, slow)[0], any_halo=min(allowed(*o, tG, Trh, cu, law)[0] for o in ob.values()))
        s = .004; a = r["half_time_shift_percent"] > 10; ex = {k: s/r[k]["cusps"] for k in CUR}; sl = {k: s/r[k]["cusps_slow"] for k in CUR}; r["excess_published_share_fast"] = ex; r["excess_published_share_slow"] = sl; r["status"] = {k: "violated" if a or .01*ex[k] > 10 else "passed" if sl[k] < 1 else "undecided" for k in CUR}
        rows.append(r); print("%.3g %s c/edge %.2g shift %.2g%%" % (r["m_GeV"], r["label"], r["c_over_edge"], r["half_time_shift_percent"]), {k: "%.1e/%.1e %s" % (ex[k], sl[k], r["status"][k][:5]) for k in CUR})
    # decay of N inside a clump against the exclusion: energy held by the filled shell over the energy of delta, times Gamma_N/Gamma
    out["N_decay_inside_clump_ratio_largest"] = max(4/(pi*max(g["y_delta_over_m"], 1e-3))*1e-12/(p["m_GeV"]) for p in H3 for g in p["generations"][:1]); out["points"] = rows; save("g1_clumps.json", out)
