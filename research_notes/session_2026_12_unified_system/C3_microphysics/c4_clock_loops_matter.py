"""Clock functions with couplings, loop vacuum energy, slope of m(phi), dark matter and baryons."""
from common import *
P1 = [p for p in json.load(open("c1_background.json"))["points"] if p["case"] != "old"]; C3 = {(p["m_GeV"], p["case"]): p for p in json.load(open("c3_couplings.json"))["points"]}
h, om = ST["h"], ST["omega_m"]; RDE = (1-om)*3*(h*2.1332e-42)**2*MPL**2; lam = .129; out = {"rho_DE_GeV4": RDE}
# 1 what happens when the minimum of chi moves to chi_0 (phi/q from 26 to 31) for couplings to chi and not to chi-A
t = []
for p in P1:
    m, al = p["m_GeV"], p["alpha"]; mu = C3[(m, p["case"])]["H"].get("mu_GeV", float("nan")); y = C3[(m, p["case"])]["Y"]["y_for_3_colours"]; X = .5*MPL
    t.append(dict(m_GeV=m, case=p["case"], higgs_tree_energy_over_DE=-(mu*X)**2/4/lam/RDE, fermion_loop_over_DE=12*(y*X)**4/64/math.pi**2/RDE, scalar_photon_shift_of_dlnalpha=X/C3[(m, p["case"])]["S"]["Lambda"]))
out["moving_minimum_if_coupled_to_chi"] = t
# 2 F(phi) near today and at the end of the plateau
U, I = tuneC(2e3/UNIT, 2.73e-21); ph = [p for p in P1 if p["m_GeV"] == 2e3][0]["phi_today_over_q"]
out["F"] = {"phi_today_over_q": ph, "lnF_today": U.lnF(ph*U.q)[0], "dlnF_dphi_today": U.lnF(ph*U.q)[1], "scan": {str(z): U.lnF(z*U.q)[0] for z in (24., 24.5, 25., 26., 27., 28., 29., 30., 31., 32., 33.)}}
z = brentq(lambda z: -U.lnF(z*U.q)[0]-math.log(1/2.73e-21), 24.1, 31); out["F"]["phi_over_q_where_Gamma_reaches_m_for_undressed_coupling_alpha=2.7e-21"] = z
dF = abs(out["F"]["dlnF_dphi_today"])
out["induced_coupling_of_phi_to_photons_today"] = [dict(m_GeV=p["m_GeV"], case=p["case"], d_e=4*p["alpha"]*dF*math.exp(-out["F"]["lnF_today"])) for p in P1]   # (m/Lambda)^2/(16 pi^2)=4 alpha/pi, order of magnitude
# birefringence of the symmetric variant M2 with an undressed axial coupling to chi: chi follows eps*phi today
eps = .0152; dphi = .3; out["M2_undressed_today"] = [dict(m_GeV=p["m_GeV"], case=p["case"], rotation_rad_for_dphi_03=eps*dphi*MPL/2/C3[(p["m_GeV"], p["case"])]["P"]["Lambda"]) for p in P1]
# 3 loops
L = []
for m in (.002, .05, .2, 2., 20., 200., 2e3, 1.2e4):
    r = m**4/64/math.pi**2/RDE          # e: d ln m/d phi. V'=4 e V1, V''=16 e^2 V1 (+4 e' V1)
    L.append(dict(m_GeV=m, V1_over_DE=r, slope_max_from_force=1/4/r, slope_max_from_curvature=math.sqrt(1/16/r), derivative_of_slope_max=1/4/r, mass_step_allowed_dm_over_m=1/4/r))
out["loops"] = L
mt = [("electron", 5.11e-4, 4), ("top", 172.5, 12), ("Higgs", 125.2, 1)]; out["same_problem_in_quintessence"] = [dict(field=a, V1_over_DE=g*m**4/64/math.pi**2/RDE, slope_max=RDE/(4*g*m**4/64/math.pi**2)) for a, m, g in mt]
# tree force of the oscillating condensate on phi if m has a slope e: 3H dphi/dt=-e rho_chi, dphi/dN = -e while chi dominates
out["tree_slope"] = [dict(m_GeV=p["m_GeV"], case=p["case"], dphi_per_unit_slope=p["efolds_chi_domination"], slope_max_for_freeze_shift_1em5=1e-5/p["efolds_chi_domination"]) for p in P1]
# 4 dark matter and baryons
D = []
for p in P1:
    m, T = p["m_GeV"], p["T_dec_Gamma_eq_H"]; g = gs(T); mx = 12.6*(5.3/3)**(4/3)*(106.75/g)**(1/3)*(m/1e4)*(1e-3/T); pt = m/2*(2.348e-13/T)*(3.91/g)**(1/3)
    B = p["B"]; D.append(dict(m_GeV=m, case=p["case"], T_dec=T, B=B, m_X_min_GeV=mx, v_today_at_min_km_s=pt/mx*3e5, m_X_max_GeV=m/2, possible=mx < m/2,
        branching_at_m_X_min=B*m/2/mx, branching_at_m_X_max=B, gravity_floor_of_branching=(m/MPL)**2/p["alpha"]/64/math.pi, eps_B_times_branching_needed=8.7e-11*4*m/3/T, B_mesogenesis_window=bool(11 <= m <= 100 and 3e-23 < p["Gamma_GeV"] < 5e-21), above_sphaleron_T=T > 131.7))
out["matter"] = D; out["matter_not_from_chi_max_fraction"] = .01/3
for k in ("rho_DE_GeV4", "F", "same_problem_in_quintessence"): print(k, out[k])
for k in ("moving_minimum_if_coupled_to_chi", "loops", "matter", "M2_undressed_today", "induced_coupling_of_phi_to_photons_today"):
    print(k)
    for r in out[k]: print("  ", {a: (float("%.3g" % b) if isinstance(b, float) else b) for a, b in r.items()})
save("c4_clock_loops_matter.json", out)
