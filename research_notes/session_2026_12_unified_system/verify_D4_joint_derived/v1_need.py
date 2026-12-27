"""Mass of delta at the release that brings the scatter to 5 percent, the fit with the largest scatter, bisection in ln mu; mu0=mu exp(1.5 dN)."""
from v1_modes import *
from scipy.optimize import brentq
from multiprocessing import Pool
import v1_modes; v1_modes.PH = (.98, 1.02)
def one(m):
    al = min(30*4.77e-23/(m*UNIT), 1.7e-20); r = []
    for f in ("pd_pantheonplus_d1",):
        d = make(m, al, f); S = Modes(d); g = lambda q: math.log(S.scatter(math.exp(q))/.05); v = S.scatter(0.); mu = math.exp(brentq(g, math.log(.005), math.log(3.), xtol=.1)) if v > .05 else 1e-6; r.append(dict(fit=f, vacuum=v, mu=mu, mu0=mu*math.exp(1.5*d["dN"]), r_shift=d["r"]["r_shift"]))
    return dict(m=m, m_GeV=m*UNIT, alpha=al, mu0=max(x["mu0"] for x in r), fits=r)
if __name__ == "__main__":
    out = []
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(one, (1e-14, 3e-13, 1e-11, 3e-11)): out.append(r); json.dump(out, open(os.path.join(HERE, "v1_need.json"), "w"), indent=0, default=float); print(r, flush=True)
