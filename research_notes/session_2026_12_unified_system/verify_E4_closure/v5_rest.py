"""V7, V8: items of (10) that the map leaves out, bounds valid for every mass; sizes of the proposed change of chi_0 and E_b; friction and background without phi quanta."""
from vstar import *
from v2_edges import medge, f3
o = {}
# white noise of any non-linear structure on l=2500: at most (k/k_H)^3, k_H = aH at the latest allowed decay
T = 5.96e-3; g = 10.75; a = 2.3486e-13/T*(3.91/g)**(1/3); Hh = math.sqrt(math.pi**2*g/90)*T*T/MP; kH = a*Hh/1.97327e-14*3.0857e24; k = 2500/13900; o["amplitude on l=2500"] = dict(k_horizon_per_Mpc=kH, k_l2500_per_Mpc=k, bound_on_noise_over_A_s=(k/kH)**3/2.1e-9, limit=.01)
# waves: only Delta N_eff matters (frequencies far above any detector). 5 percent of the mass of all matter that sits in merging near-critical stars
dn = lambda s, T: (r := .05*s)*g*math.pi**2/30/(7/4*math.pi**2/30)*1.   # rho_gw/rho_rad at 1 MeV in units of one neutrino flavour
o["waves"] = dict(share_of_matter_in_merging_stars_at_decay_for_Delta_N_0p17=.17/dn(1., T), energy_limited_star_share_first_halo={str(m): float((1.33*.5*(h := H(m)).mu1*size(h.mu1, h.H1)[1]**2/GA)**(1/3)/h.mu1) for m in (2., 200., 6500.)})
# shorter era: N(era)=2/3 ln(Hd/alpha), Hd ~ chi0^4, A_s ~ E_b^4/chi0^2; the contrast at the decay must stay below 0.3
q = []
for m in (2., 60., 200., 2000.):
    h = H(m); need = math.log(1.686/.3)
    for al in (4.77e-23/m, 1.9e-20*m/2): N = 2/3*math.log(h.H1/al)+need; c = .5*math.exp(-3/8*N); q.append(dict(m=m, alpha=al, chi0=c, E_b=2.2e16*math.sqrt(c/.5)))
o["shorter era"] = dict(rows=q, chi0=[min(z["chi0"] for z in q), max(z["chi0"] for z in q)], E_b=[min(z["E_b"] for z in q), max(z["E_b"] for z in q)])
S = json.load(open(os.path.join(BASE, "D3_clumps", "d3_halos.json")))["points"]; E = json.load(open(os.path.join(BASE, "E2_remnants", "s1_spectrum.json"))); o["first halos H/m, old tables and with phi quanta"] = [[(p["m_GeV"], p["generations"][0]["H_over_m"], p["generations"][0]["M_g"]) for p in S[::3]], [(p["m_GeV"], p["generations"][0]["H_over_m"], p["generations"][0]["M_g"]) for p in E]]
AL = (2.5e-23, 6.5e-22, 1.7e-20); o["old background (H x2.04, mass x0.65)"] = dict(violated=[f3(medge(lambda m: low(H(m, 2.04, .65), a)[0])) for a in AL], not_harmless=[f3(medge(lambda m: high(H(m, 2.04, .65), a), 10, 6500, 22)) for a in AL])
print(json.dumps(o, indent=0)); json.dump(o, open(os.path.join(HERE, "v5_rest.json"), "w"), indent=0)
