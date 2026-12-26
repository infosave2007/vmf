"""Allowed (m, alpha) for every coupling. Limits are interpolated between the solved points; evaporation threshold 0.1."""
from c3_couplings import *
P1 = [p for p in json.load(open("c1_background.json"))["points"] if p["case"] != "old"]; Q = {(p["m_GeV"], p["case"]): p for p in json.load(open("c3_couplings.json"))["points"]}
M = sorted({p["m_GeV"] for p in P1}); CS = ("low", "mid", "high"); chi0 = .5*MPL
rs = [(p["m_GeV"], p["r_shift"]) for p in P1 if p["case"] == "mid"]; mcap = math.exp(np.interp(.415, [r for _, r in rs], [math.log(m) for m, _ in rs]))
def quench_Lmin(m, sg=60., thr=.01): return chi0/((thr*m*m*chi0**2/2*30/math.pi**2/106.75)**.125*(4*sg/m)**.5)
def amax_evap(m, key, sub, thr=.1):
    x = [math.log(Q[(m, c)]["alpha"]) for c in CS]; y = [math.log(max(Q[(m, c)][key].get(sub, 1e9), 1e-300)) for c in CS]; L = math.log(thr)
    if y[0] > L: return 0.
    for i in (0, 1):
        if y[i+1] > L: return math.exp(x[i]+(L-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]))
    return math.exp(x[2])
def region(m):
    amin = G_LIT/m; ak = rate_of_T(m/3)/m; r = dict(m_GeV=m, alpha_min_5p96MeV=amin, alpha_min_BRIEF=G_BRIEF/m, alpha_max_kinematic_T_lt_m_over_3=ak, alpha_max_T_lt_m=rate_of_T(m)/m)
    a = {}
    a["P_photon_vacuum_growth"] = m*m/64/math.pi/(chi0/float(np.interp(math.log(m), [math.log(z["m_GeV"]) for z in C2], [z["vac_chi0_over_Lambda_thr0.01"] for z in C2])))**2
    for sg in (20., 60., 200.): a[f"P_photon_plasma_sigma{sg:g}T"] = min(ak, amax_evap(m, "P", "evaporation_Primakoff"), m*m/64/math.pi/quench_Lmin(m, sg)**2)
    f2 = m*chi0; a["P_photon_EFT_f2_above_m_chi0"] = m*m/64/math.pi/(2*math.pi*f2**.5*100)**2       # f=alpha_em Lambda/(2 pi), alpha_em=1/100
    a["S_photon_Lambda_above_chi0"] = m*m/64/math.pi/chi0**2; a["G_gravity_c=1"] = (m/MPL)**2
    a["Y_singlet_fermion"] = min(ak, amax_evap(m, "Y", "evaporation"))
    yq = 174/chi0; a["Y_quark_dim5_Lambda_above_chi0"] = 3*yq**2/8/math.pi
    ah = min(ak, amax_evap(m, "H", "evaporation")); lab = None
    if m < 2*MH:
        lim = 1e-3 if m < .211 else (1e-4 if m < 5 else .1); lab = lim; ah = min(ah, lim**2*higgs_width(m)/m)
    a["H_portal"] = ah; r["alpha_max"] = a; r["portal_lab_sin_theta_max"] = lab; r["decades"] = {k: math.log10(v/amin) if v > 0 else -99 for k, v in a.items()}; return r
if __name__ == "__main__":
    C2 = json.load(open("c2_preheating.json"))["table"]; R = [region(m) for m in M]; out = {"m_cap_from_r_shift_0.415_GeV": mcap, "regions": R}
    for r in R: print("%g amin %.2g ak %.2g" % (r["m_GeV"], r["alpha_min_5p96MeV"], r["alpha_max_kinematic_T_lt_m_over_3"]), {k: "%.1f" % v for k, v in r["decades"].items()})
    print("cap", mcap)
    # lower mass for a decade in alpha, continuous scan for the plasma case
    ms = np.geomspace(20, 1.2e4, 400)
    for sg in (20., 60., 200.):
        d = [math.log10(m**3/64/math.pi/quench_Lmin(m, sg)**2/G_LIT) for m in ms]; out[f"P_plasma{sg:g}_mmin_open_and_one_decade_GeV"] = [float(np.interp(z, d, ms)) for z in (0., 1.)]; print(sg, out[f"P_plasma{sg:g}_mmin_open_and_one_decade_GeV"])
    v = [(m*m/64/math.pi/(chi0/float(np.interp(math.log(m), [math.log(z["m_GeV"]) for z in C2], [z["vac_chi0_over_Lambda_thr0.01"] for z in C2])))**2)*m/G_LIT for m in np.geomspace(1e3, 6e4, 300)]; out["P_vacuum_mmin_GeV"] = float(np.interp(0., np.log(v), np.geomspace(1e3, 6e4, 300))); out["G_mmin_GeV"] = {"c=1": (G_LIT*MPL**2)**(1/3), "c=1/64pi": (G_LIT*MPL**2*64*math.pi)**(1/3)}; out["S_mmin_GeV"] = (G_LIT*64*math.pi*chi0**2)**(1/3)
    print(out["P_vacuum_mmin_GeV"], out["G_mmin_GeV"], out["S_mmin_GeV"])
    # microphysical law Gamma(m) during the switch-off of m at the end of the plateau, against Gamma=alpha m
    U, I = tuneC(2e3/UNIT, 2.73e-21); o = U.cyc(I["phase"], .5, trace=True); L = o["late"]; n = float(np.interp(32.99*U.q, L.y[0], L.t)); T = 2.348e-13*math.exp(I["N0"]-n); H = U.H((L.sol(n)[1]*math.exp(-3*n))**2/2+U.V(L.sol(n)[0])[0])*UNIT
    al = 2.73e-21; out["thermalisation_when_m_equals_T_relic"] = dict(efolds_after_today=n-I["N0"], T_relic_GeV=T, H_GeV=H, rate_over_H_law_alpha_m=al*T/H, rate_over_H_two_photon_law=al*T*(T/2e3)**2/H, rate_over_H_fermion_or_Higgs_portal_below_threshold=0.); print(out["thermalisation_when_m_equals_T_relic"])
    # gravitons and chi quanta
    q1 = json.load(open(os.path.join(HERE, "..", "verify_H2_one_action_cycle", "v6_quanta.json")))["tensor"]["q1_over_hbar"]; G = []
    for p in P1:
        d = np.load(os.path.join(WORK, f"tr_{p['m_GeV']:g}_{p['case']}.npz"))["t"]; i = int(np.argmax(d[:, 1] < p["Gamma_GeV"])); G.append(dict(m_GeV=p["m_GeV"], case=p["case"], dNeff_gravitons_upper=7.4*2*q1/1.9742296*d[i, 5]/(3*d[i, 1]**2*MPL**2)))
    out["gravitons"] = G; print(max(g["dNeff_gravitons_upper"] for g in G)); save("c7_region.json", out)
