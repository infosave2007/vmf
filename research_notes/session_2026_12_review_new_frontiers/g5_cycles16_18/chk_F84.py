# Independent check: remove the 'pt_latent_frac > 0' condition from 2nd-bounce detection and rerun controls.
import sys, re, importlib.util, json
p = sys.argv[1]
src = open(p).read()
src2 = src.replace("            and pt_latent_frac > 0.0\n            and phase_frac_peak > 0.90\n", "")
assert src2 != src
src2 = src2.replace('DEFAULT_OUTPUT_PATH = VER /', 'DEFAULT_OUTPUT_PATH = VER / "IGNORED_" /')
open(p.replace('.py','_nogate.py'),'w').write(src2)
spec = importlib.util.spec_from_file_location('f84ng', p.replace('.py','_nogate.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
keys=['rho_c_peak_n0','first_bounce_t_ms','second_qcd_bounce_t_ms','peak_explosion_energy_bethe','t_final_s','steps']
for lab, mc, sd, lf in [('ctrl40_hadronic',2.35,False,0.0),('15Msun',1.45,True,0.2),('40_crossover',2.35,True,0.0)]:
    r = m.run_1d_collapse(lab, mc, soft_delta=sd, pt_latent_frac=lf, t_end_s=0.28)
    print(lab, {k:r[k] for k in keys})
# also: same detection but max_steps limit hit? run 40 Msun PT 0.2 with more steps
