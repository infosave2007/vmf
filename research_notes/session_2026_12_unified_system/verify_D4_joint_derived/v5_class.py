"""V5. Penalty at l=2-10 by direct CLASS runs at the shift r solved here (no table), ten fits at 2 TeV and 6 TeV, the tightest also around the claimed edge."""
from bgd import *
from multiprocessing import Pool
SC = os.environ["UNI_SCRATCH"]+"/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"; sys.path[:0] = [SC+"work_audit/classy_mod", CC, CC+"/likelihood"]
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658])
FT = {r["data"].replace("planck_desi", "pd")+("_d1" if r["delta0"] == 1 else "_d03"): r for r in json.load(open(CC+"/data/v8_likelihood_fits.json"))["fits"] if r["model"] == "strong_screening"}
def cl(a):
    f, r = a; import mcmc_v9 as mc; from classy import Class; q = FT[f]; os.environ["CUSC_U"] = repr(2*math.sqrt(6)*r); t = os.path.join(CACHE, "t%d.dat" % os.getpid()); b = os.path.join(CACHE, "p%d.dat" % os.getpid()); mc.write_table(t, mc.late_table(q["omega_m"], q["h"], q["c_de"], q["x_s_over_x0"], q["delta0"])[2]); k = np.geomspace(1e-7, 10, 3000); np.savetxt(b, np.c_[k, q["A_s_1e9"]*1e-9*(k/.05)**(q["n_s"]-1)], fmt="%.12e")
    c = Class(); c.set({"h": q["h"], "omega_b": q["omega_b_h2"], "omega_cdm": q["omega_c_h2"], "tau_reio": q["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 40, "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": t, "use_ppf": "no", "Pk_ini_type": "external_Pk", "command": "cat "+b}); c.compute(); y = c.raw_cl(20)["tt"][2:11]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); l = np.arange(2, 11); return y*l*(l+1)/2/math.pi
if __name__ == "__main__":
    l = np.arange(2, 11); P = {2: (1e-11, 1.7e-20), 6: (3e-11, 1.7e-20)}; J = []
    for f in FT:
        J.append((f, 0.))
        for v in P.values(): J.append((f, make(*v, f)["r"]["r_shift"]))
    J += [("pd_d1", r) for r in (.4155, .43)]
    with Pool(int(os.environ.get("NP", "2"))) as p: D = p.map(cl, J)
    z = {j[0]: d for j, d in zip(J, D) if j[1] == 0}; o = [dict(fit=j[0], r=j[1], penalty=float(.86*np.sum((2*l+1)*(PL/d-PL/z[j[0]]+np.log(d/z[j[0]]))))) for j, d in zip(J, D) if j[1]]; json.dump(o, open(os.path.join(HERE, "v5_class.json"), "w"), indent=0); [print(x) for x in o]
