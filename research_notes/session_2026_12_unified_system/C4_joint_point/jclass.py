"""CLASS spectra with own shift of the frozen field and own occupation n(k); penalties at l=2-10; forecast for ideal data. Low-level method as verify_C2_noise/w4_class.py, own copy with polarisation."""
from jlib import *
SC = os.environ["UNI_SCRATCH"].rstrip("/")+"/"; K = SC+"work_c_joint/"; CC = "/home/user/infosave2007/cuscuton-cycles/verification"
sys.path[:0] = [SC+"work_audit/classy_mod", CC, CC+"/likelihood"]
import classy; from classy import Class
import mcmc_v9 as mc
assert "classy_mod" in classy.__file__
PL = np.array([225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658])
def cl(st, r, fac=None, pol=False):
    q = FITS[st]; os.environ["CUSC_U"] = repr(float(2*math.sqrt(6)*r)); nm = K+"jb%d.dat" % os.getpid(); pk = K+"jp%d.dat" % os.getpid()
    mc.write_table(nm, mc.late_table(q["omega_m"], q["h"], q["c_de"], q["x_s_over_x0"], q["delta0"])[2]); k = np.geomspace(1e-7, 10, 2500)
    np.savetxt(pk, np.c_[k, q["A_s_1e9"]*1e-9*(k/.05)**(q["n_s"]-1)*(fac(k) if fac else 1.)], fmt="%.12e"); c = Class()
    c.set({"h": q["h"], "omega_b": q["omega_b_h2"], "omega_cdm": q["omega_c_h2"], "tau_reio": q["tau"], "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": .06, "T_ncdm": .71611, "output": "tCl,pCl" if pol else "tCl", "l_max_scalars": 60, "Omega_Lambda": 0,
           "fluid_equation_of_state": "cuscuton", "cuscuton_file": nm, "use_ppf": "no", "Pk_ini_type": "external_Pk", "command": "cat "+pk}); c.compute(); z = c.raw_cl(50); t = {x: z[x]*(2.7255e6)**2 for x in (("tt", "te", "ee") if pol else ("tt",))}; c.struct_cleanup(); c.empty(); return t
def pen(C, C0, fs=.86):
    l = np.arange(2, 11); D, D0 = (x["tt"][2:11]*l*(l+1)/2/math.pi for x in (C, C0)); return float(fs*np.sum((2*l+1)*(PL/D+np.log(D)-PL/D0-np.log(D0))))
def factor(N, al, law="m", kind="quintic"):
    """1+2n(k), k in 1/Mpc today: k(l=2)=2/14000"""
    x = np.geomspace(1e-4, 40*max(N.T/N.k2, .05), 60); n = np.array([vn.occ(q*N.k2, N.m0, N.W, N.T, al, law, kind) for q in x]); return lambda k: 1+2*np.exp(np.interp(np.log(np.clip(k*7000., x[0], x[-1])), np.log(x), np.log(n+1e-300)))
def penalties(fit, r, N, al, law="m", kind="quintic"):
    c0 = cl(fit, 0.); a = cl(fit, r); f = factor(N, al, law, kind); b = cl(fit, r, f); return dict(shift=pen(a, c0), total=pen(b, c0), total_fsky1=pen(b, c0, 1.), D2_ratio=float(b["tt"][2]/c0["tt"][2]), D3_ratio=float(b["tt"][3]/c0["tt"][3]), D10_ratio=float(b["tt"][10]/c0["tt"][10]), factor_l2=float(f(np.array([1/7000.]))[0]))
def forecast(st, rr):
    """ideal data (no noise, fsky=1): expected Delta chi^2 between the shifted and the unshifted spectrum, TT and TT+TE+EE, l=2-40"""
    c0 = cl(st, 0., pol=True); out = {}
    for r in rr:
        a = cl(st, r, pol=True); s = [0., 0., 0.]
        for l in range(2, 41):
            A = np.array([[a["tt"][l], a["te"][l]], [a["te"][l], a["ee"][l]]]); B = np.array([[c0["tt"][l], c0["te"][l]], [c0["te"][l], c0["ee"][l]]]); x = a["tt"][l]/c0["tt"][l]
            t = (2*l+1)*(x-1-math.log(x)); M = A @ np.linalg.inv(B); s[0] += t; s[1] += (2*l+1)*(np.trace(M)-2-math.log(np.linalg.det(M))); s[2] += t if l < 11 else 0
        out[str(r)] = dict(TT_l2_10=s[2], TT_l2_40=s[0], TT_TE_EE_l2_40=s[1], D_ratio={str(l): float(a["tt"][l]/c0["tt"][l]) for l in (2, 3, 4, 5, 10, 20, 40)}, EE_ratio={str(l): float(a["ee"][l]/c0["ee"][l]) for l in (2, 3, 5, 10)})
    return out
def quad_pen(n, r, _c={}):
    """larger of two quadratic forms of C1 (tracked pieces, CLASS pieces)"""
    if not _c:
        import importlib.util as u; s = u.spec_from_file_location("c11", os.path.join(ROOT, "C1_background_quanta", "c11_penalty.py")); z = u.module_from_spec(s); s.loader.exec_module(z); _c["f"] = z.pen
    return max(_c["f"](n, r))
