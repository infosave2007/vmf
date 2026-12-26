"""All seven items at one point for the ten fits, own background, own noise, CLASS run at the own shift. Usage: pts.py name m,alpha ..."""
from own import *
import copy
from multiprocessing import Pool
SC = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658])
def spectrum(fit, r, fac=None):
    if "mc" not in globals():
        sys.path[:0] = [SC+"work_audit/classy_mod", CC, CC+"/likelihood"]; global mc, Class
        import mcmc_v9 as mc; from classy import Class
    q = FITS[fit]; os.environ["CUSC_U"] = repr(float(2*sqrt(6)*r)); a, b = (WORK+"/%s%d.dat" % (x, os.getpid()) for x in "ab"); mc.write_table(a, mc.late_table(q["omega_m"], q["h"], q["c_de"], q["x_s_over_x0"], q["delta0"])[2])
    k = np.geomspace(1e-7, 10, 2000); np.savetxt(b, np.c_[k, q["A_s_1e9"]*1e-9*(k/.05)**(q["n_s"]-1)*(1 if fac is None else fac(k))], fmt="%.12e"); c = Class()
    c.set({"h": q["h"], "omega_b": q["omega_b_h2"], "omega_cdm": q["omega_c_h2"], "tau_reio": q["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 40, "Omega_Lambda": 0, "fluid_equation_of_state": "cuscuton", "cuscuton_file": a, "use_ppf": "no", "Pk_ini_type": "external_Pk", "command": "cat "+b})
    c.compute(); t = c.raw_cl(20)["tt"][2:11]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); l = np.arange(2, 11); return t*l*(l+1)/2/pi
def cost(D, D0): l = np.arange(2, 11); return float(np.sum((2*l+1)*(PL/D-PL/D0+np.log(D/D0))))
def qtab():
    t = [r for r in json.load(open(HERE+"/u1_quanta.json")) if r[0] == "main" and r[3]]; x, y = np.log([r[1] for r in t]), np.log([r[2] for r in t]); return lambda C: exp(np.interp(log(C), x, y))
def chain(J, n=5, off=.05):
    """n cycles in a row with all functions and numbers fixed, start off the return phase"""
    ph = J.ph+off; X0, M0 = J.ex["X"], J.Mt; out = []
    for i in range(n):
        K = copy.copy(J); K.ex = expand(J.mod(), ph, getattr(J, "chi0", .5)); R = K.ex["R"]; K.Mt = M0*K.ex["X"]/X0; K.N0 = .25*log(R/(J.orr*J.x0)); M = K.mod()
        def f(n, y): V, Vp = M.V(y[0]); e = exp(-3*n); H = M.H((y[1]*e)**2/2+V+R*exp(-4*n)+K.Mt*e); return [y[1]*e/H, -Vp/e/H]
        r = solve_ivp(f, (K.N0-8, K.N0), [K.ex["phi"], 0.], method="LSODA", rtol=1e-10, atol=[1e-13, 1e-15], max_step=.1); K.ytoday = r.y[:, -1]
        try: K.after()
        except AssertionError: out.append("trap"); break
        out.append([float(K.phe), float(K.ex["phi"]), float(K.nb)]); ph = K.phe
    return out
def point(a):
    m, al, fit = a; k = dict(m=m, alpha=al, fit=fit)
    try:
        J = Joint(fit, m, al, qtab(), .01544); J.noise_setup(**(dict(K=6., dk=.05) if fit.endswith('d03') else {})); c = chain(J); T = Tdec(m, al); mG = m*J.unit
        x = np.geomspace(1e-4, 30, 50); n = np.array([occ(q*J.k2()/J.H0, J.m0, J.W, J.T, al) for q in x]); fac = lambda q: 1+2*np.exp(np.interp(np.log(np.clip(q*7000., x[0], x[-1])), np.log(x), np.log(n+1e-300)))
        d0, d1, d2 = spectrum(fit, 0.), spectrum(fit, J.r), spectrum(fit, J.r, fac); sp = {f"{l}+{q}": J.spread(l, q) for l in ("m", "m3") for q in ("quintic", "septic")}
        k.update(P=J.P, C=J.C, delta=J.dl, charge=J.R0/J.hb, phase=J.ph, N0=J.N0, N_cycle=J.nb, m_GeV=mG, T_dec=T, r_shift=J.r, fNL=J.fNL, S=J.S, vac=sp["m+quintic"]["vac"], vac_septic=sp["m+septic"]["vac"], spread={q: v["total"] for q, v in sp.items()}, n_long=sp["m+quintic"]["n0"], amax=J.amax() if al < 1e-22 else None, amax_septic=J.amax("m", "septic") if al < 1e-21 else None,
                 thermal_factor_l2=float(fac(1/7000.)), k2_over_T=J.k2T, W=J.W, T_rel_H0=J.T, penalty=.86*cost(d2, d0), penalty_shift=.86*cost(d1, d0), penalty_fsky1=cost(d2, d0), D2=float(d2[0]/d0[0]), dNeff_grav=6.1429*2*.01544*J.hb/J.ex["R"], cycles=sum(q != "trap" for q in c), phase_scatter=max(abs(c[i][0]-c[i-1][0]) for i in range(1, 5)) if "trap" not in c else None, law=[J.ex["law"], J.lawc])
        k["items"] = {"1": k["cycles"] == 5 and k["phase_scatter"] < 1e-5, "2": k["penalty"] < 2, "3": {q: v < .05 for q, v in k["spread"].items()}, "4": .005 < T < mG, "5": abs(k["fNL"]+.9) < 10.2 and abs(J.S) < .01, "6": k["dNeff_grav"] < .17, "7": k["cycles"] == 5}
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:200]
    return k
if __name__ == "__main__":
    nm = sys.argv[1]; out = []; J = [(*map(float, x.split(",")), f) for x in sys.argv[2:] for f in sorted(FITS) if f.endswith(os.environ.get("FITSET", ""))]
    fn = HERE+f"/pts_{nm}.json"; out = [r for r in json.load(open(fn)) if "fail" not in r] if os.path.exists(fn) else []; J = [j for j in J if j not in [(r["m"], r["alpha"], r["fit"]) for r in out]]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(point, J):
            out.append(r); json.dump(out, open(HERE+f"/pts_{nm}.json", "w"), indent=0, default=float); s = r.get("spread", {})
            print("%.3g %.3g %s" % (r["m"], r["alpha"], r["fit"]), r.get("fail") or "P %.3f C %.1f q %.4f r %.4f T %.5f pen %.3f (%.3f fs1) vac %.4f spr %s amax %s f2 %.4g dph %.1e" % (r["P"], r["C"], r["charge"], r["r_shift"], r["T_dec"], r["penalty"], r["penalty_fsky1"], r["vac"], {q: round(float(v), 4) for q, v in s.items()}, r["amax"], r["thermal_factor_l2"], r["phase_scatter"] or -1), flush=True)
