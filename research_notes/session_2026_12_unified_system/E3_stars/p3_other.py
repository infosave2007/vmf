"""Numbers for items 1, 2, 6: first halos, formation time with the two published coefficients, seeds at the violent collapse, energy balance of the stars of block D4, direct collapse, limits for other masses."""
from p1_map import *
GAM = .0543; o = dict(first_halos=[], D4_stars=[], direct_collapse=[])
for mG in (2., 7.2, 26., 60., 200., 800., 2000., 6600.):
    M = Mod(mG); H, R, v, z, tau = M.halo(M.mu1, 1.); t = 2/3/H; F = 1.34; ml = (F*.5*M.mu1*v*v/GAM)**(1/3)/MUC; rc = z**-.8          # cusp rho~r^-1.5 cut where m v(r) r=1
    o["first_halos"].append(dict(m_GeV=mG, H_over_m=H, mass_over_critical=M.mu1/MUC, mass_g=M.mu1*8*math.pi*MP*MP/mG*GEVG, v=v, mvR=z, form_time_b07_over_t=tau/t, form_time_b003_over_t=tau/t*.03/.7, seed_mass_share=rc**1.5, seed_over_critical=rc**1.5*M.mu1/MUC, core_halo_star_over_critical=math.sqrt(.5/GAM)*v/MUC, energy_limited_star_over_critical=ml, halo_mass_needed_over_first_same_v=1/ml**3))
    print({k: float("%.3g" % x) for k, x in o["first_halos"][-1].items()})
D = json.load(open(os.path.join(HERE, "..", "verify_D4_joint_derived", "v8_stars.json")))
for s in D["stars"]:
    x3 = s["share"]**3/s["eps"]**2; o["D4_stars"].append(dict(m_GeV=s["m_GeV"], alpha=s.get("alpha"), over_critical_by_law=s["over_critical"], released_energy_over_halo_energy=x3, over_critical_energy_limited=s["over_critical"]*s["eps"]**(2/3)/s["share"])); print({k: x and float("%.3g" % x) for k, x in o["D4_stars"][-1].items()})
for q in json.load(open(os.path.join(HERE, "..", "D3_clumps", "d6_clump_decay.json"))):
    T = q["T_dec_GeV"]; worst = min(beta_lim(M)/7.06e-18*(M/1e15)**-.5 for M in np.geomspace(1e10, 1e15, 60))*1.64e-9/(.75*T); worst = min(worst, 3e-28/7.06e-18*1.64e-9/(.75*T)); o["direct_collapse"].append(dict(m_GeV=q["m_GeV"], alpha=q["alpha"], share_no_spin=q["black_holes"]["beta_no_spin"], strictest_limit_any_mass=worst))
print(o["direct_collapse"][0], max(d["share_no_spin"]/d["strictest_limit_any_mass"] for d in o["direct_collapse"]))
json.dump(o, open(os.path.join(HERE, "p3_other.json"), "w"), indent=0, default=float)
