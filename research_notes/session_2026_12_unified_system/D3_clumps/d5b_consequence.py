"""Same joint solution as jlib.bg with the charge of the phi quanta added to the radiation that freezes phi. No function of the model is changed; P, C, delta, B, V_DE are fitted as before.
Reported: new P, shift, spread of chi_0 with the decay channel closed (vacuum noise) and with Gamma=alpha m, epochs of domination."""
from dlib import *
def one(p, Q=None, fit=BASE):
    m, lab, al = p; Q = QP if Q is None else Q; qs = q_of_C(MAIN); out = dict(m_GeV=m*UN, label=lab, alpha=al, q_phi=Q, fit=fit)
    for name, add in (("without", 0.), ("with", Q)):
        U, I, o, r = cfit.solve(FITS[fit], m, al, SHAPES[MAIN], lambda C: qs(C)+add, spec(2.), C=190., full=True); N = Noise(U, I, r["delta"], r["N1"]); z = N.total(al, "closed", "quintic"); w = N.total(al, "m", "quintic")
        out[name] = dict(P=r["P"], C=r["C"], delta=r["delta"], R0=r["R0_over_hbar"], r_shift=r["r_shift"], fNL=r["fNL"], spread_vacuum=z["vacuum"], spread_law_alpha_m=w["total"], S_over_zeta=r["S_over_zeta"], fNL_=r["fNL"])
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    QP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.22; J = [(p, QP, BASE) for p in PTS]+[((1e-14, "mid", alphas(1e-14)["mid"]), QP, f) for f in FITS if f != BASE]
    with Pool(2) as p: out = p.starmap(one, J)
    json.dump(out, open(os.path.join(D3, "d5b_consequence.json"), "w"), indent=0, default=float)
    for o in out: print(o["m_GeV"], o["label"], o["fit"], {k: [round(o[n][k], 4) for n in ("without", "with")] for k in ("P", "C", "r_shift", "spread_vacuum", "fNL")}, "%.3g %.3g" % (o["without"]["spread_law_alpha_m"], o["with"]["spread_law_alpha_m"]), flush=True)
