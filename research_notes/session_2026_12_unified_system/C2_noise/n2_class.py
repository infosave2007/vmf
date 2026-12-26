"""Penalty at l=2-10 of thermal chi quanta plus a shift of the frozen field, with CLASS transfer functions.

Primordial spectrum A_s (k/kp)^(ns-1) coth(x2 k/(2 k2)), k2=1.43e-4/Mpc, x2=k(l=2)/T at the release of chi. C_l(r)=aa+2 r ab+r^2 bb from three runs per x2.
Costs as in verify_H2 v5_class.py: Gaussian l=2-10 with f_sky 0.86, and the two low-l TT bins. Needs UNI_SCRATCH.
"""
import json, math, os, sys
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
W = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; K = W+"work_c_noise/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"
sys.path[:0] = [W+"work_audit/classy_mod", CC, CC+"/likelihood"]
import numpy as np, classy
from classy import Class
import mcmc_v9 as mc
from multiprocessing import Pool
assert "classy_mod" in classy.__file__
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658])
D = np.load(W+"data/planck2018_plik_lite_lensing_desi_dr2.npz"); U = 2*math.sqrt(6); X2 = [.2, .3, .5, .8, 1., 1.5, 2., 3., 4., 5., 7., 10., math.inf]
fit = {r["data"].replace("planck_desi", "pd")+("_d1" if r["delta0"] == 1 else "_d03"): r for r in json.load(open(CC+"/data/v8_likelihood_fits.json"))["fits"] if r["model"] == "strong_screening"}
def cl(r, u, x2, tab=True):
    os.environ["CUSC_U"] = repr(u); name = K+"bg_%d.dat" % os.getpid(); pk = K+"pk_%d.dat" % os.getpid()
    mc.write_table(name, mc.late_table(r["omega_m"], r["h"], r["c_de"], r["x_s_over_x0"], r["delta0"])[2])
    k = np.geomspace(1e-7, 20, 3000); f = 1. if math.isinf(x2) else 1/np.tanh(np.minimum(x2*k/2.86e-4, 50.)); np.savetxt(pk, np.c_[k, r["A_s_1e9"]*1e-9*(k/.05)**(r["n_s"]-1)*f], fmt="%.12e")
    par = {"h": r["h"], "omega_b": r["omega_b_h2"], "omega_cdm": r["omega_c_h2"], "tau_reio": r["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 60, "Omega_Lambda": 0,
           "fluid_equation_of_state": "cuscuton", "cuscuton_file": name, "use_ppf": "no"}
    par.update({"Pk_ini_type": "external_Pk", "command": "cat "+pk} if tab else {"n_s": r["n_s"], "A_s": r["A_s_1e9"]*1e-9})
    c = Class(); c.set(par); c.compute(); t = c.raw_cl(40)["tt"]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); return t
def costs(C, C0):
    l = np.arange(2, 11); f = l*(l+1)/2/math.pi; m, a = C[2:11]*f, C0[2:11]*f; b = []
    for q in (C, C0):
        c = q[2:]; b.append(sum(((D["lowl_X_data"][i]-D["lowl_bweight"][s] @ c[s])/D["lowl_X_sig"][i])**2 for i, s in enumerate(slice(D["lowl_blmin"][i], D["lowl_blmax"][i]+1) for i in range(2))))
    return float(.86*np.sum((2*l+1)*(PL*(1/m-1/a)+np.log(m/a)))), float(b[0]-b[1]), (m/a).tolist()
def job(n):
    r = fit[n]; o = {}; t0 = None
    for x2 in reversed(X2):
        z, p, q = cl(r, 0., x2), cl(r, U, x2), cl(r, -U, x2); t0 = z if t0 is None else t0; ab, bb = (p-q)/4, (p+q)/2-z; e = {}
        if math.isinf(x2): o["table_against_analytic"] = float(np.max(abs(cl(r, 0., x2, False)[2:11]/z[2:11]-1)))
        for s in (0., .0151, .1, .1807, .3, .4, .4913): g, b, m = costs(z+2*s*ab+s*s*bb, t0); e[str(s)] = {"gauss": g, "two_bin": b, "D_ratio_l2_l3_l10": [m[0], m[1], m[8]]}
        rr = np.linspace(0, 1, 501); gs = [costs(z+2*s*ab+s*s*bb, t0)[0] for s in rr]; e["r_max_for_2"] = float(rr[[g < 2 for g in gs]][-1]) if min(gs) < 2 else None; o[str(x2)] = e
    return n, o
if __name__ == "__main__":
    out = {}
    with Pool(int(os.environ.get("NP", "1"))) as p:
        for n, o in p.imap(job, sorted(fit)): out[n] = o; print(n, o["table_against_analytic"], {x: (round(o[x]["0.0"]["gauss"], 2), round(o[x]["0.1807"]["gauss"], 2)) for x in o if x != "table_against_analytic"}, flush=True); json.dump(out, open("n2_class.json", "w"), indent=0)
