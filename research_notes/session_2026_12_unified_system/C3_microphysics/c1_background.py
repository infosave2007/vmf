"""Background of variant C re-solved for every (m, alpha): decay temperature, highest temperature, B, own large-scale shift."""
from common import *
from multiprocessing import Pool
def job(a):
    mG, lab, al = a; m = mG/UNIT
    try:
        U, I = tuneC(m, al); d = dN(U, I, names=("radiation", "today")); o, t = trace(U, I)
        c = U.cyc(I["phase"], .5); i = t[:, 2].argmax(); k = 9.1e-34*math.exp(c.get("n_end", float("nan")))/2.348e-4
        L = o["late"]; ph = float(np.interp(I["N0"], L.t, L.y[0]))/U.q; b = np.where(t[:, 4] > t[:, 1]**2*3*MPL**2/2)[0]
        np.savez(os.path.join(WORK, f"tr_{mG:g}_{lab}.npz"), t=t, al=al, m=mG) if WORK else None
        G = al*mG
        return dict(m_GeV=mG, case=lab, alpha=al, Gamma_GeV=G, T_dec_Gamma_eq_H=T_of_rate(G), T_RH_Gamma_eq_3H=T_of_rate(G/3), T_max_no_blocking=t[i, 2], P=U.P, B=U.B,
                    R_today=d["R_today"], S_over_zeta=d["S_over_zeta"], fNL=d["fNL_rad"], N1=d["N1"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), phi_today_over_q=ph, efolds_chi_domination=(t[b[-1], 0]-t[b[0], 0]) if len(b) else 0,
                    k_l2_over_T=k, phase_error=abs(c["phi_end"]-I["phase"]) if "phi_end" in c else None, quanta_over_chi_when_chi_starts=float(np.interp(o["n_switch"], t[:, 0], t[:, 5]/t[:, 4])))
    except Exception as e: return dict(m_GeV=mG, case=lab, alpha=al, fail=repr(e)[:150])
if __name__ == "__main__":
    J = []
    for mG in (.05, .2, 2., 20., 200., 2e3, 8e3, 1.2e4, 6e4):
        lo = G_LIT/mG; hi = rate_of_T(mG/3)/mG
        for lab, al in (("low", lo), ("mid", math.sqrt(lo*hi)), ("high", hi)): J.append((mG, lab, al))
    J += [(.05, "old", 1e-6), (200., "old", 1e-6)]
    with Pool(2) as p: out = p.map(job, J, chunksize=1)
    for r in out: print({k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in r.items()})
    save("c1_background.json", {"unit_GeV": UNIT, "Gamma_min": {"literature_5.96MeV": G_LIT, "BBN_only_3.67MeV": G_BBN, "BRIEF_5MeV_Gamma_eq_H": G_BRIEF}, "T(Gamma=H)_at_literature_limit": T_of_rate(G_LIT), "points": out})
