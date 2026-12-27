"""Penalty at l=2-10 as a function of the shift r of the frozen field, ten fits, CLASS; own low-level run following verify_C4_joint_point/pts.py. No thermal factor (channel closed at release, k2/T > 500)."""
from dj import *
SC = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"; sys.path[:0] = [SC+"work_audit/classy_mod", CC, CC+"/likelihood"]
import mcmc_v9 as mc
from classy import Class
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658]); RG = (0., .02, .05, .1, .2, .3, .4, .5, .65, .8)
def D(fit, r):
    q = FITS[fit]; os.environ["CUSC_U"] = repr(float(2*sqrt(6)*r)); a, b = (os.path.join(CACHE, "%s%d.dat" % (x, os.getpid())) for x in "ab"); mc.write_table(a, mc.late_table(q["omega_m"], q["h"], q["c_de"], q["x_s_over_x0"], q["delta0"])[2])
    k = np.geomspace(1e-7, 10, 2000); np.savetxt(b, np.c_[k, q["A_s_1e9"]*1e-9*(k/.05)**(q["n_s"]-1)], fmt="%.12e"); c = Class()
    c.set({"h": q["h"], "omega_b": q["omega_b_h2"], "omega_cdm": q["omega_c_h2"], "tau_reio": q["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 40, "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": a, "use_ppf": "no", "Pk_ini_type": "external_Pk", "command": "cat "+b})
    c.compute(); t = c.raw_cl(20)["tt"][2:11]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); l = np.arange(2, 11); return t*l*(l+1)/2/pi
if __name__ == "__main__":
    l = np.arange(2, 11); out = {}
    for f in ALL:
        d = [D(f, r) for r in RG]; out[f] = [float(np.sum((2*l+1)*(PL/x-PL/d[0]+np.log(x/d[0])))) for x in d]; print(f, [round(.86*x, 3) for x in out[f]], flush=True); save("b2_penalty.json", dict(r=RG, fsky1=out))
