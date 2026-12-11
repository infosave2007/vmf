"""Reviewer check F66: (1) synchrotron unit error inherited from F62 in Part C; (2) polarization inconsistency; (3) tritium inventory of the 'T-decay' D-D breeder."""
import sys, math
sys.path.insert(0, "verification")
import nvg_frontier66_practical_spin_polarized_DHe3_reactor_audit as f
import nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit as f62
b = f62._fusion_and_losses_mw_m3("DHe3", 75.0, 0.85, n_e_1e20=2.0, polarized=True, B_tesla=12.0)
Te = 0.85*75.0; t = Te/511.0
psyn_fix = 0.03*6.21e-17*144.0*2e20*Te*(1+2.5*t)/1e6
print(f"Part C base (75 keV, 12 T, pol x1.5): Pfus={b['P_fus_MW_m3']:.3f} Pbrem={b['P_brem_MW_m3']:.3f} Psyn(script)={b['P_syn_MW_m3']:.2e} Psyn(NRL coeff, same 0.03 transparency)={psyn_fix:.2f} MW/m^3")
print(f"  rad_frac script = {(b['P_brem_MW_m3']+b['P_syn_MW_m3'])/b['P_fus_MW_m3']:.3f};  corrected = {(b['P_brem_MW_m3']+psyn_fix)/b['P_fus_MW_m3']:.3f}  (>1 => no burning plasma at 12 T)")
sp = f.compute_spin_survival()
print(f"Part B equilibrium P_D*P_He3={sp['P_D_P_He3']:.3f} -> sigma boost {sp['sigma_boost_factor']:.3f}; but Part C uses x1.50 and mix scan x1.45")
pol_eq = f62._bosch_hale_sigmav_m3_s(75.0,"DHe3")*sp['sigma_boost_factor']/ (f62._bosch_hale_sigmav_m3_s(75.0,"DHe3")*1.5)
print(f"  => P_fus overstated by factor {1/pol_eq:.3f} relative to the script's own spin-survival result")
for pw in (0.0, 0.5):
    s = f.compute_spin_survival(p_wall=pw)
    print(f"  p_wall={pw}: boost={s['sigma_boost_factor']:.3f}")
pa = f.compute_fuel_supply_and_breeding()
he3 = pa["He3_burn_kg_per_yr"]; T_rate = 0.5*he3*(3.01605/3.01603)  # half of He3 via T decay, kg T/yr
tau_T = 12.32/math.log(2)
print(f"He3 burn {he3:.1f} kg/yr; 'T-decay' route needs ~{T_rate:.1f} kg/yr tritium decaying -> steady inventory ~{T_rate*tau_T:.0f} kg T per 1 GWe (world stock ~25-30 kg)")
print("breeder He3 cost asserted:", 1.5e5, "USD/kg -> fuel LCOE", pa["fuel_cost_dd_breeder_USD_per_MWh"])
