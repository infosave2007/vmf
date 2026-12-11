import importlib.util, sys
src=open('/home/user/vmf/verification/nvg_frontier84_ccsn_40msun_qcd_phase_transition_1d_hydro_audit.py').read()
old="            and pt_latent_frac > 0.0\n            and phase_frac_peak > 0.90\n"
assert old in src
src=src.replace(old,"")
src=src.replace('DEFAULT_OUTPUT_PATH = VER / "','DEFAULT_OUTPUT_PATH = Path("/dev/null") / "')
open('f84_vgate.py','w').write(src)
spec=importlib.util.spec_from_file_location('f84v','f84_vgate.py');m=importlib.util.module_from_spec(spec);sys.modules['f84v']=m;spec.loader.exec_module(m)
keys=['rho_c_peak_n0','first_bounce_t_ms','second_qcd_bounce_t_ms','peak_explosion_energy_bethe','t_final_s','steps','peak_qcd_phase_fraction']
for lab,mc,sd,lf in [(sys.argv[1],float(sys.argv[2]),sys.argv[3]=='1',float(sys.argv[4]))]:
    r=m.run_1d_collapse(lab,mc,soft_delta=sd,pt_latent_frac=lf,t_end_s=0.28)
    print(lab,{k:r.get(k) for k in keys},flush=True)
