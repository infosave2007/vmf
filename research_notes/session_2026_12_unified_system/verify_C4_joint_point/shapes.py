"""Largest alpha allowed by item 3 (own code) for other smooth F and other windows of the mass switch-off, against the 5 MeV edge and the shift penalty.
Tight fits: pd_d1 (penalty, thermal part) and pd_pantheonplus_d1 (vacuum part). P is solved again for each shape; charge from u1_quanta.json."""
from pts import *
def tab(lab):
    t = sorted([r for r in json.load(open(HERE+"/u1_quanta.json")) if r[0] == lab and r[3]], key=lambda r: r[1]); x, y = np.log([r[1] for r in t]), np.log([r[2] for r in t]); return lambda C: exp(y[0]+(log(C)-x[0])*(y[-1]-y[0])/(x[-1]-x[0]))
CASE = {"main": ("main", {}), "edge 1.5": ("edge 1.5", dict(edge=1.5)), "edge 1": ("edge 1", dict(edge=1.)), "C step 3": ("C step 3", dict(cst=(0., 3.))), "C step 5": ("C step 5", dict(cst=(0., 5.))), "C step 8": ("C step 8", dict(cst=(0., 8.))), "C step septic 4": ("C step septic 4", dict(ckind="septic")),
        "off 31.2-34": ("main", dict(off=(31.2, 34.))), "off 31.5-32.25": ("main", dict(off=(31.5, 32.25))), "off 32.5-34": ("main", dict(off=(32.5, 34.))), "off 31.2-35": ("main", dict(off=(31.2, 35.))), "off 31.2-36": ("main", dict(off=(31.2, 36.)))}
def job(a):
    c, m, fit = a; k = dict(case=c, m=m, fit=fit)
    try:
        q, kw = CASE[c]; al = 2e-24; J = Joint(fit, m, al, tab(q), .01544, **kw); J.noise_setup(); a5 = brentq(lambda x: Tdec(m, 10**x)/.005-1, -30, -16); e = J.amax(); k.update(P=J.P, C=J.C, charge=J.R0/J.hb, r_shift=J.r, vac=J.spread("closed")["vac"], alpha_item3=e, alpha_5MeV=10**a5, decades=log(e/10**a5)/log(10) if e else None, W=J.W, H_release_H0=J.Hr/J.H0, cycles=sum(q != "trap" for q in chain(J, 3)), penalty=.86*cost(spectrum(fit, J.r), spectrum(fit, 0.)) if fit == "pd_d1" else None)
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:150]
    return k
if __name__ == "__main__":
    W = [(c, m) for c in ("off 31.2-34", "off 31.2-35", "off 31.2-36", "off 32.5-34", "C step 8", "C step 5", "edge 1.5") for m in (3e-14, 1e-13, 3.9e-13)]+[("edge 1", 1e-13), ("C step 3", 1e-13), ("off 31.5-32.25", 1e-13)]; out = []
    with Pool(2) as p:
        for r in p.imap(job, [(c, m, f) for c, m in W for f in ("pd_d1", "pd_pantheonplus_d1")]): out.append(r); print({k: ("%.4g" % v if isinstance(v, float) else v) for k, v in r.items()}, flush=True); json.dump(out, open(HERE+"/shapes.json", "w"), indent=0, default=float)
