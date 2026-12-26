"""Variants A and B with the background solved again for every alpha (m, E_b, delta refitted); noise as in the grid of C. Extra for B: strength of the cosine."""
from nmodes import *
from multiprocessing import Pool
VAR = {"main": {}, "no_bath": dict(noT=True), "two_photon": dict(law="m3"), "fermions": dict(law="fermi"), "septic": dict(kind="septic"), "smooth": dict(kind="smooth"),
       "two_photon+septic": dict(law="m3", kind="septic"), "two_photon+smooth": dict(law="m3", kind="smooth"), "fermions+septic": dict(law="fermi", kind="septic"), "fermions+smooth": dict(law="fermi", kind="smooth")}
def cosine(U, I):
    """phi (scaled to P=40) where the vacuum fluctuation of chi in the cosine reaches f: hbar m^2/(16 pi^2 F f^2)=1, and A/chi_0 there"""
    hb = hbar(I["Eb"]); L = math.log(hb*U.m**2/16/math.pi**2/U.f**2); q = brentq(lambda p: U.lnF(p)[0]-L, U.Fw[0]+1e-3, U.Fw[1])
    return dict(lnF=L, phi40=q/U.q, A_over_chi0=ramp(q, *U.Aw, U.S)[0], ln_ratio_on_plateau=L-U.lnF(U.Fw[1])[0])
def job(a):
    lab, al = a
    try:
        U, I, o, s = point_AB(lab, al); P = Point(U, I); mG = U.m*I["Eb"]**2/MPL; Td = tdec(al, U.m, I["Eb"])
        r = dict(variant=lab, alpha=al, E_b=I["Eb"], m=U.m, m_GeV=mG, T_dec_GeV=Td, item4=bool(5e-3 < Td < mG), A_s=P.As, delta_fit=P.dl, n_end=P.nb, N0=I["N0"], **{k: float(v) for k, v in P.d.items()}, r_shift=-P.d["dphi_dzeta"]/2/math.sqrt(6),
                 m0_over_H0=U.m/P.H0, T_over_H0=P.T/P.H0, H_release_over_H0=P.rel["H"]/P.H0)
        for v, kw in VAR.items(): r[v] = P.run(**kw)[0]
        if lab == "B": r["cosine_strength"] = cosine(U, I)
        return r
    except Exception as e: return dict(variant=lab, alpha=al, fail=repr(e)[:200])
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for r in p.imap(job, [(l, a) for a in (1e-6, 1e-10, 1e-14, 1e-18, 1e-20, 1e-22) for l in "BA"]):
            out.append(r); print({k: (v if not isinstance(v, dict) or "rms_vacuum" not in v else {x: float("%.3g" % v[x]) for x in ("rms_vacuum", "rms_total", "factor_l2")}) for k, v in r.items()}, flush=True); json.dump(out, open("n6_AB.json", "w"), indent=0, default=float)
