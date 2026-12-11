"""Reviewer check F62: (1) p-11B <sigma v> vs the script's own quoted NS benchmarks; (2) synchrotron unit error."""
import sys, math, numpy as np
sys.path.insert(0, "verification")
import nvg_frontier62_aneutronic_pB11_and_spin_polarized_DHe3_fusion_audit as f
print("pB11 <sv> [m^3/s] script vs NS values quoted in script comment (line 108):")
for T, ref in [(50,8.6e-24),(100,8.7e-23),(150,2.0e-22),(200,2.9e-22),(250,3.35e-22),(300,3.45e-22),(350,None)]:
    print(f"  T={T:4d} keV  NS-model={f._pb11_exact_maxwellian_m3_s(T):.3e}  Putv-model*1.2={1.2*f._pb11_exact_maxwellian_m3_s(T,updated_putvinski=True):.3e}  quoted={ref}")
# NRL cyclotron: P = 6.21e-28 B[G]^2 n[cm^-3] T[eV] W/cm^3  ->  SI with B[T], n[m^-3], T[keV]:
c_si = 6.21e-28 * 1e8 * 1e-6 * 1e3 * 1e6
print("NRL cyclotron coefficient in SI (B[T], n[m^-3], T[keV]) =", c_si, " script uses 6.21e-22 (ratio", c_si/6.21e-22, ")")
for fuel, Ti, r, pol in [("DHe3",105.0,1.0,True),("DHe3",105.0,1.0,False),("pB11",350.0,0.35,False)]:
    o = f._fusion_and_losses_mw_m3(fuel, Ti, r, polarized=pol, avalanche_boost=(fuel=="pB11"))
    Te = r*Ti; t = Te/511.0
    Psyn_fixed = 0.03 * c_si * 100.0 * 2e20 * Te * (1+2.5*t) / 1e6
    print(f"{fuel} Ti={Ti} Te/Ti={r} pol={pol}: Pfus={o['P_fus_MW_m3']:.2f} Pbrem={o['P_brem_MW_m3']:.2f} Psyn(script)={o['P_syn_MW_m3']:.2e}  Psyn(NRL x0.03)={Psyn_fixed:.2f} MW/m^3 -> Q_rad+syn corrected = {o['P_fus_MW_m3']/(o['P_brem_MW_m3']+Psyn_fixed):.2f} (script {o['Q_rad_plus_syn']:.2f})")
# scan-boundary check for pB11 optimum
for Tmax in (350, 500, 700):
    best=max(f._fusion_and_losses_mw_m3("pB11",float(T),0.35,avalanche_boost=True)["Q_rad_Pfus_over_Pbrem"] for T in np.linspace(15,Tmax,200))
    print(f"pB11 Putv Te/Ti=0.35 peak Q_rad for scan up to {Tmax} keV: {best:.3f}")
