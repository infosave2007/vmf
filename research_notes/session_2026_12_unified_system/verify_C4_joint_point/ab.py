"""Variants A and B at slow decay with own code (own_ab.py is own.py with chi_0 as a parameter). C=1 and P=40 are not imposed: E_b and m are taken from j7_ab.json and P is solved, so P=40 and A_s=2.1e-9 are the test of his joint fit."""
import sys; sys.dont_write_bytecode = True
import own_ab; sys.modules["own"] = own_ab
from pts import *
class JAB(Joint):
    def __init__(s, fit, m, al, Q, Eb, **kw):
        r = FITS[fit]; s.chi0 = kw["chi0"]; s.fit = fit; s.h = r["h"]; s.hb = (Eb/MP)**4; s.unit = Eb**2/MP; s.H0 = s.h*H100/s.unit; s.x0 = 3*s.H0**2; s.om = r["omega_m"]; s.orr = 4.18e-5/s.h**2
        s.base = dict(m=m, al=al, d0=r["delta0"], xs=r["x_s_over_x0"]*s.x0, cde=r["c_de"], Eb=Eb, **kw); s.dl, s.C, s.P, s.ph, s.m, s.al = .0098, 1., 40., 1.309, m, al
        s.R0 = Q*s.hb
        for it in range(2): s.fitP(); s.late(); s.after(); s.ph = s.phe
        kp = .05/(s.h/2997.92458)*s.H0*exp(s.N0); T = lambda d: 1+log(s.massless(kp*math.e, s.mod(dl=d))/s.massless(kp/math.e, s.mod(dl=d)))/2-NS; s.dl = brentq(T, .007, .013, xtol=1e-7); s.dN(); s.As = s.N1**2*s.massless(kp, s.mod())
    def fitP(s):
        f = lambda P: expand(Mod(**{**s.base, "P": P, "C": s.C, "R0": s.R0}), s.ph, s.chi0)["phi"]-PHF*P
        a, b = s.P, s.P+.02; fa, fb = f(a), f(b)
        for _ in range(25):
            c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = f(b)
            if abs(fb) < 1e-9: break
        s.P = b; s.ex = expand(s.mod(), s.ph, s.chi0)
def job(a):
    lab, al, fit = a; R = {(r["variant"], r["alpha"], r["fit"]): r for r in json.load(open(HERE+"/../C4_joint_point/j7_ab.json"))}[lab, al, fit]; k = dict(variant=lab, alpha=al, fit=fit)
    try:
        J = JAB(fit, R["m"], al, .036+2*.01544, R["E_b"], **(dict(chi0=.5) if lab == "A" else dict(chi0=.6, f=.2))); J.noise_setup(); d0 = spectrum(fit, 0.)
        k.update(P=J.P, A_s=J.As, delta=J.dl, r_shift=J.r, fNL=J.fNL, T_dec=Tdec(J.m, al, R["E_b"]), penalty=.86*cost(spectrum(fit, J.r), d0), spread={f"{l}+{q}": J.spread(l, q)["total"] for l in ("m", "m3") for q in ("quintic", "septic")}, cycles=sum(q != "trap" for q in chain(J)) if lab == "A" else None, builder={x: R[x] for x in ("r_shift", "spread", "fNL")}, builder_penalty=R["penalty"]["total"])
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:200]
    return k
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for r in p.imap(job, [(v, 1e-20, f) for v in "AB" for f in ("pd_d1", "pd_union3_d1", "pd_pantheonplus_d1")]+[("B", 1e-24, "pd_d1")]): out.append(r); print(r, flush=True); json.dump(out, open(HERE+"/ab.json", "w"), indent=0, default=float)
