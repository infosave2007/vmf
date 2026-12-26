"""Low-l cost of a shift of the frozen field, with CLASS (true recombination, neutrinos, cuscuton perturbations).
C_l(r)=aa+2r ab+r^2 bb from three runs (shift 0, +, - 2 sqrt6 per unit zeta); any r then follows without a new run.
Control: a fourth run at an intermediate shift. Classy copy with one extra line (initial delta phi=CUSC_U*curvature_ini) from the audit H4.
"""
import json, math, os, sys
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
W = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; K = W+"work_verify_cycle/"
CC = "/home/user/infosave2007/cuscuton-cycles/verification"
sys.path[:0] = [W+"work_audit/classy_mod", CC, CC+"/likelihood"]
import numpy as np, classy
from classy import Class
import mcmc_v9 as mc
assert "classy_mod" in classy.__file__
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658])
D = np.load(W+"data/planck2018_plik_lite_lensing_desi_dr2.npz"); U = 2*math.sqrt(6)
fit = {r["data"].replace("planck_desi", "pd")+("_d1" if r["delta0"] == 1 else "_d03"): r for r in json.load(open(CC+"/data/v8_likelihood_fits.json"))["fits"] if r["model"] == "strong_screening"}
def cl(r, u):
    os.environ["CUSC_U"] = repr(u); name = K+"bg_%d.dat" % os.getpid()
    mc.write_table(name, mc.late_table(r["omega_m"], r["h"], r["c_de"], r["x_s_over_x0"], r["delta0"])[2])
    c = Class(); c.set({"h": r["h"], "omega_b": r["omega_b_h2"], "omega_cdm": r["omega_c_h2"], "n_s": r["n_s"], "A_s": r["A_s_1e9"]*1e-9, "tau_reio": r["tau"],
        "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 60, "Omega_Lambda": 0,
        "fluid_equation_of_state": "cuscuton", "cuscuton_file": name, "use_ppf": "no"}); c.compute()
    t = c.raw_cl(40)["tt"]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); return t
def costs(C, C0):
    l = np.arange(2, 11); f = l*(l+1)/2/math.pi; m, a = C[2:11]*f, C0[2:11]*f
    g = float(np.sum((2*l+1)*(PL*(1/m-1/a)+np.log(m/a)))); b = []
    for q in (C, C0):
        c = q[2:]; b.append(sum(((D["lowl_X_data"][i]-D["lowl_bweight"][s] @ c[s])/D["lowl_X_sig"][i])**2 for i, s in enumerate(slice(D["lowl_blmin"][i], D["lowl_blmax"][i]+1) for i in range(2))))
    return {"gauss_l2_10": .86*g, "gauss_fsky1": g, "two_bin_lowTT": float(b[0]-b[1]), "D2": float(m[0]), "D3": float(m[1])}
if __name__ == "__main__":
    # shifts r in units of the V7 shift: own values are read from v2_points.json when present
    P = json.load(open("v2_points.json")); sh = {"V7": 1., "A": -P["A:pd_dovekie_d1"]["joint"]["dphi_dzeta"]/U, "B": -P["B:pd_dovekie_d1"]["joint"]["dphi_dzeta"]/U}
    out = {"shifts_r": sh, "cases": {}}
    for n, r in fit.items():
        z, p, q = cl(r, 0.), cl(r, U), cl(r, -U); ab, bb = (p-q)/4, (p+q)/2-z
        C = lambda s: z+2*s*ab+s*s*bb
        row = {k: costs(C(s), z) for k, s in sh.items()}; row["adiabatic_D2_D3"] = [float(z[2]*3/math.pi), float(z[3]*6/math.pi)]
        g = np.linspace(0, 1, 1001); row["r_max_gauss"] = float(g[[costs(C(s), z)["gauss_l2_10"] < 2 for s in g]][-1]); row["r_max_two_bin"] = float(g[[costs(C(s), z)["two_bin_lowTT"] < 2 for s in g]][-1])
        if n == "pd_d1": t = cl(r, .4*U); row["quadratic_form_check"] = float(np.max(abs(t[2:11]/C(.4)[2:11]-1)))
        out["cases"][n] = row; print(n, json.dumps(row), flush=True)
        json.dump(out, open("v5_class.json", "w"), indent=1)
