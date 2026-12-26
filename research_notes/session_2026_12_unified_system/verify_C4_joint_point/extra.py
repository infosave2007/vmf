"""(1) corners of the friction and fermion rectangles with the longer range of exact phase; (2) one point with only the window of the switch-off widened (31.2,34), Gamma=alpha m and quintic kept, above the published nucleosynthesis limit, ten fits. Choice (2) was made after the result was known."""
from pts import *
def job(a):
    lab, m, al, f, kw, K = a; J = Joint(f, m, al, qtab(), .01544, **kw); J.noise_setup(**(dict(K=6., dk=.05) if f.endswith("d03") else dict(K=K))); s = J.spread(); T3 = Tdec(m, al, c=3.); c = chain(J)
    return dict(label=lab, m=m, alpha=al, fit=f, vac=s["vac"], total=s["total"], r_shift=J.r, penalty=.86*cost(spectrum(f, J.r), spectrum(f, 0.)), penalty_fsky1=cost(spectrum(f, J.r), spectrum(f, 0.)), T_G_eq_H=Tdec(m, al), T_G_eq_3H=T3, fNL=J.fNL, cycles=sum(q != "trap" for q in c))
if __name__ == "__main__":
    P = "pd_pantheonplus_d1"; A = [("corner", m, al, P, {}, 60.) for m, al in ((1.4e-13, 2.9e-23), (1.4e-13, 2.4e-23), (1.4e-13, 2.2e-20), (1.3e-13, 2.4e-23), (1e-14, 2.4e-23), (1e-14, 2.2e-20))]+[("wide window", 3.6e-13, 1.2e-24, f, dict(off=(31.2, 34.)), 30.) for f in sorted(FITS)]; out = []
    with Pool(2) as p:
        for r in p.imap(job, A): out.append(r); print({k: ("%.5g" % v if isinstance(v, float) else v) for k, v in r.items()}, flush=True); json.dump(out, open(HERE+"/extra.json", "w"), indent=0, default=float)
