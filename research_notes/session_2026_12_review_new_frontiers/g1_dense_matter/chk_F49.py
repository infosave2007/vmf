import sys, dataclasses, math
sys.path.insert(0,'/home/user/vmf/verification'); sys.dont_write_bytecode=True
import nvg_frontier49_full_rhf_sigma_omega_rho_pi_symmetry_audit as f49, nvg_frontier41_bridge8soft_heldout_and_vector_weakening_j0614_audit as f41, nvg_two_condensate_unified_audit as b2, nvg_frontier44_rhf_one_pion_exchange_symmetry_energy_audit as f44
p=f41._calibrate_jl_model(31.0,60.0); n0=p.n0_fm3
pz=dataclasses.replace(p,g_rho=0.0,Lambda_v=0.0)
r=b2.symmetry_energy_at_density(pz,n0); print('Hartree S at g_rho=0 (kinetic only):',r['S_total_MeV'], 'M*/M',r['M_eff_over_M_N'])
print({k:v for k,v in r.items() if isinstance(v,float)})
print('pi',f44._sym_energy_1pi(pz,n0,1/3,nq=18)[2])
for nm,g,m,ch in (('sig',p.g_s_ch,p.m_s,'scalar'),('om',p.g_omega,p.m_omega,'vector')):
  print(nm,g,m,f49._sym_energy_meson_fock(pz,n0,g,m,ch))
# energy per nucleon shift in SNM by Fock terms (saturation spoiled?)
HB=f49.HBARC
k=(1.5*math.pi**2*n0)**(1/3)*HB; ms=f49._mstar_snm_at_n(p,n0)
es=p.g_s_ch**2*2*f49._fock_pair_3d(k,k,ms,p.m_s,'scalar')/HB**3/n0
ew=p.g_omega**2*2*f49._fock_pair_3d(k,k,ms,p.m_omega,'vector')/HB**3/n0
print('SNM E/A Fock shift at n0: sigma',es,'omega',ew,'sum',es+ew)
print('params',p)
