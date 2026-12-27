"""Residual friction of delta below threshold: rate alpha_res m(phi) with alpha_res=alpha U^4 (light neutrinos). Largest alpha_res that keeps the spread of chi_0 below 5 percent. Background friction is the full alpha, the bath rate is alpha_res."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "C4_joint_point"))
from jlib import *
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); D1 = [f for f in sorted(FITS) if f.endswith("d1")]
def edge(N, law, Tf, lo=-34., hi=-8.):
    f = lambda q: math.log(N.rms(10**q, law=law, kind="quintic", Tf=Tf)["total"]/.05)
    if f(lo) > 0: return None
    return 10**hi if f(hi) < 0 else 10**brentq(f, lo, hi, xtol=.01)
def job(a):
    m, al, f = a; k = dict(m=m, m_GeV=MASS(m, 2.2e16), alpha=al, fit=f)
    try:
        U, I, o, r = bg(m, al, f, full=False); N = Noise(U, I, r["delta"], r["N1"]); T0 = 2.7255*8.617333e-14
        k.update(P=float(U.P), vacuum=N.rms(0., bath=False)["vacuum"], res_m=edge(N, "m", 1.), res_fermi_nu=edge(N, "fermi", .7138), res_m_nu=edge(N, "m", .7138), T_release_eV=float(N.T*I["H0"]*2.435e27*(2.2e16/2.435e18)**2), T_release_over_H0=float(N.T), window_H0=float(N.W), alpha_H_eq_at_T=float(1/N.T))
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:100]
    return k
if __name__ == "__main__":
    q = 1.98767e14; J = [(m/q, 1e-22, f) for m in (26., 2., 10., .5, 30.) for f in ("pd_pantheonplus_d1", "pd_d1", "pd_desy5_d1")]+[(m/q, al, "pd_pantheonplus_d1") for m, al in ((2., 1e-20), (10., 6e-20), (.5, 3e-21))]+[(m/q, 1e-22, f) for m in (26., 2.) for f in ("pd_dovekie_d1", "pd_union3_d1")]; out = []
    if len(sys.argv) > 1: J = J[:1]
    with Pool(2) as p:
        for r in p.imap(job, J): out.append(slim(r)); print(json.dumps(slim(r)), flush=True); json.dump(out, open(os.path.join(HERE, "l5_noise.json"), "w"), indent=0)
