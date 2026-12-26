"""A and B: own fit of m, E_b, delta for each alpha; rms of chi_0; what the earlier estimate missed (no amplification by the switch-off, k only above 1e12 H0)."""
import w4_class as w4
from w3_grid import *
def job(a):
    lab, al = a; U, I = w4.fit_AB(lab, al, "pd_dovekie_d1"); N = Noise(U, I, fitC=False); o = dict(variant=lab, alpha=al, m=U.m, E_b=I["Eb"], A_s=N.As, r_shift=-N.d["dphi_dzeta"]/2/math.sqrt(6), k_l2_over_T=N.k2/N.T, main=N.rms(al), septic=N.rms(al, kind="septic")["total"], two_photon=N.rms(al, law="m3")["total"], two_photon_septic=N.rms(al, law="m3", kind="septic")["total"])
    q = (N.k > 1e12) & (N.k <= N.k2); vac = np.concatenate([N.pre*N.kl**3*(N.M[:, 0]**2/2/N.kl+N.M[:, 1]**2*N.kl/2), N.Ph]); N.rms(al); n = N.n
    o["earlier_recipe_k_above_1e12H0"] = math.sqrt(np.trapezoid(((1+2*n)*vac)[q], np.log(N.k[q])))/U.chi0; o["earlier_recipe_all_k"] = o["main"]["product_absent"]
    if lab == "B":
        L = math.log(N.a.hb*U.m**2/(4*math.pi*U.f)**2); p = brentq(lambda q: U.lnF(q)[0]-L, 24.001, 31.); A = vbg.ramp(p, *U.Aw, U.S)[0]; o["cosine"] = dict(lnF_critical=L, phi=p, A_over_chi0=A, ln_excess_at_phi31=L-U.lnF(31.)[0])
    return o
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for o in p.imap(job, [(v, a) for a in (1e-6, 1e-10, 1e-14, 1e-18, 1e-22) for v in "BA"]): out.append(o); print(json.dumps(o, default=float), flush=True); json.dump(out, open("w5_ab.json", "w"), indent=0, default=float)
