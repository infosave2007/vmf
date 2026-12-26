"""Penalty at l=2-10 with CLASS run at the own shift and with the own occupation n(k) (no coth, no interpolation in k/T or in the shift).
Own backgrounds for every data set. Usage: w4_class.py part. Needs UNI_SCRATCH."""
from vn import *
SC = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; K = SC+"work_verify_c_noise/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"
sys.path[:0] = [SC+"work_audit/classy_mod", CC, CC+"/likelihood"]
import classy; from classy import Class
import mcmc_v9 as mc
assert "classy_mod" in classy.__file__
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658]); X2LIM = 30.
def cl(st, r, fac):
    """r>0: delta phi=-2 sqrt6 r zeta; CLASS curvature_ini=-zeta (synchronous delta_g<0 for curvature_ini>0), hence the plus sign"""
    q = S[st]; os.environ["CUSC_U"] = repr(float(2*math.sqrt(6)*r)); nm = K+"b%d.dat" % os.getpid(); pk = K+"p%d.dat" % os.getpid()
    mc.write_table(nm, mc.late_table(q["omega_m"], q["h"], q["c_de"], q["x_s_over_x0"], q["delta0"])[2]); k = np.geomspace(1e-7, 10, 2500)
    np.savetxt(pk, np.c_[k, q["A_s_1e9"]*1e-9*(k/.05)**(q["n_s"]-1)*fac(k)], fmt="%.12e"); c = Class()
    c.set({"h": q["h"], "omega_b": q["omega_b_h2"], "omega_cdm": q["omega_c_h2"], "tau_reio": q["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl", "l_max_scalars": 40, "Omega_Lambda": 0,
           "fluid_equation_of_state": "cuscuton", "cuscuton_file": nm, "use_ppf": "no", "Pk_ini_type": "external_Pk", "command": "cat "+pk}); c.compute(); t = c.raw_cl(20)["tt"]*(2.7255e6)**2; c.struct_cleanup(); c.empty(); return t[2:11]
def pen(C, C0):
    l = np.arange(2, 11); D, D0 = (x*l*(l+1)/2/math.pi for x in (C, C0)); return float(.86*np.sum((2*l+1)*(PL/D+np.log(D)-PL/D0-np.log(D0))))
def fit_AB(lab, al, st):
    """m to the freeze point, E_b to A_s, delta to n_s; own secant"""
    kw = dict(chi0=.5, m=7.336e-11) if lab == "A" else dict(chi0=.6, f=.2, m=2.714e-11); E = [5.8e15 if lab == "A" else 2.5e15]; g = []
    for i in range(10):
        U, I = tune(S[st], Eb=E[-1], al=al, **kw); kw["m"] = U.m; rel = release(U, I); d, _ = tilt(U, I, rel); a = After(U, I, rel, d)
        if not i: N1 = dN(U, I, names=("radiation",))["N1"]
        g.append(math.log(N1**2*a.massless(a.pivot())/AS))
        if abs(g[-1]) < 1e-4: break
        sl = 4. if i == 0 else (g[-1]-g[-2])/math.log(E[-1]/E[-2]); E.append(E[-1]*math.exp(-g[-1]/sl))
    return U, I
def case(lab, m, al, st):
    U, I = solve_C(m, al, st) if lab == "C" else fit_AB(lab, al, st); rel = release(U, I); a = After(U, I, rel, .01); d = dN(U, I); r = -d["dphi_dzeta"]/2/math.sqrt(6)
    W = (U.off[1]-U.off[0])/rel["v"]*a.H0; T = a.T/a.H0; k2 = a.k2()/a.H0
    def fac(k):
        x = np.geomspace(1e-4, 40*max(T/k2, .05), 70); n = [occ(q*k2, U.m/a.H0, W, T, al) for q in x]; return 1+2*np.exp(np.interp(np.log(np.clip(k*7000., x[0], x[-1])), np.log(x), np.log(np.array(n)+1e-300)))
    one = lambda k: 1+0*k; c0 = cl(st, 0., one); f2 = float(fac(np.array([1/7000.]))[0]); return dict(variant=lab, m=U.m, E_b=I["Eb"], alpha=al, set=st, r_shift=r, k_l2_over_T=k2/T, factor_l2=f2, penalty_shift=pen(cl(st, r, one), c0), penalty_total=pen(cl(st, r, fac), c0), R_today=d["R_today"], fNL=d["fNL_rad"])
if __name__ == "__main__":
    part = sys.argv[1]; J = {"c1": [("C", 1e-11, 1e-10, s) for s in sorted(S)], "c2": [("C", 1e-17, 1e-10, "pd_d1"), ("C", 1e-17, 1e-6, "pd_d1"), ("C", 1e-11, 1e-6, "pd_d1"), ("C", 1e-11, 1e-14, "pd_d1"), ("C", 1e-14, 1e-10, "pd_d1"), ("C", 1e-12, 1e-10, "pd_d1")],
        "ab": [(v, None, a, s) for v in "AB" for a in (1e-6, 1e-10, 1e-14, 1e-18) for s in ("pd_dovekie_d1", "pd_d1")]}[part]; out = []
    for j in J:
        try: o = case(*j)
        except Exception as e: o = dict(case=j, fail=repr(e)[:300])
        out.append(o); print(json.dumps(o, default=float), flush=True); json.dump(out, open(f"w4_class_{part}.json", "w"), indent=0, default=float)
