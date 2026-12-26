"""A and B with the same smooth F (C=1), slow decay, background solved at each alpha; E_b to A_s, m to the freeze point, delta to n_s. Items 1-6."""
from jclass import *
from multiprocessing import Pool
KW = {"A": (dict(chi0=.5, m=7.3e-11), 5.8e15), "B": (dict(chi0=.6, f=.2, m=2.7e-11), 2.5e15)}
QC1 = q_of_C(MAIN)(1.)
def ab(lab, al, fit):
    kw, E = KW[lab]; kw = dict(kw); st = FITS[fit]; ph = 1.309018009; sh = SHAPES[MAIN]; dl = .0104
    for it in range(9):
        U, I = vbg.tune(st, Eb=E, al=al, R0=(QC1+2*Q1T)*HB(E), P=40., C=1., phase=ph, dl=dl, **{**kw, **sh}); kw["m"] = U.m
        if it == 0: N1 = dN(U, I, names=("radiation",))["N1"]
        kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); dl, Pc = Spec.solve(sp(E), kp, 40.); n = E*(AS/(N1*N1*Pc))**.25; done = abs(n/E-1) < 1e-6; E = n
        if done: break
    d = dN(U, I, names=("radiation", "today")); return U, I, dict(E_b=E, m=U.m, delta=dl, N1=d["N1"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), fNL=d["fNL_rad"], S_over_zeta=d["S_over_zeta"], R_today=d["R_today"], N0=I["N0"])
def sp(E): return spec(2., E)
def job(a):
    lab, al, fit = a; k = dict(variant=lab, alpha=al, fit=fit)
    try:
        U, I, r = ab(lab, al, fit); N = Noise(U, I, r["delta"], r["N1"]); E = r["E_b"]; c = chain(U, I, 5); T = T_dec(U.m, al, E); mG = MASS(U.m, E); o = U.cyc(I["phase"], U.chi0); lc = late_check(U, I)
        k.update(r, m_GeV=mG, T_dec_GeV=T, k2_over_T=N.k2/N.T, A_s_noise_chain=N.As, cycles=sum(x != "trap" for x in c), phase_change=max(abs(c[i+1][0]-c[i][0]) for i in range(1, len(c)-1)) if "trap" not in c else None, Om_ratio=lc["Omega_m_ratio"], zeq_ratio=lc["z_eq_ratio"], dNeff_gravitons_max=6.1429*2*Q1T*HB(E)/o["R"], alpha_5MeV=a_of_T(U.m, 5e-3, E), alpha_strict=4.77e-23/mG, alpha_T_eq_m=a_of_T(U.m, mG, E),
                 penalty=penalties(fit, r["r_shift"], N, al), vacuum={q: N.total(al, "closed", q)["vacuum"] for q in ("quintic", "septic")}, spread={f"{l}+{q}": N.total(al, l, q)["total"] for l in ("m", "m3") for q in ("quintic", "septic")}, alpha_max_item3={f"m+{q}": aedge(N, "m", q) for q in ("quintic", "septic")})
        if lab == "B": L = math.log(N.a.hb*U.m**2/(4*math.pi*U.f)**2); p = brentq(lambda q: U.lnF(q)[0]-L, 24.001, 31.); k["strong_coupling_from_phi"] = p; k["A_over_chi0_there"] = vbg.ramp(p, *U.Aw, U.S)[0]
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:150]
    return k
if __name__ == "__main__":
    out = []; J = [(v, a, BASE) for v in "AB" for a in (1e-6, 1e-10, 1e-14, 1e-18, 1e-20, 1e-22, 1e-24, 1e-26)]+[(v, 1e-6, "pd_d1") for v in "AB"]+[(v, 1e-20, f) for v in "AB" for f in sorted(FITS) if f != BASE]+[("B", 1e-24, "pd_d1"), ("A", 1e-24, "pd_d1")]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(job, J): out.append(slim(r)); print(json.dumps(slim(r))[:900], flush=True); save("j7_ab.json", out)
