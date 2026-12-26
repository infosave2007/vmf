"""Upper mass edges set by pd_pantheonplus_d1 with the longer range of exact phase (K=60): main functions at the 5 MeV edge, and the vacuum part alone; spread at three masses each, interpolated. Also the item-3 limit of alpha over the sliver for the two tight fits."""
from pts import *
def job(a):
    m, al, f, K = a; J = Joint(f, m, al, qtab(), .01544); J.noise_setup(K=K); a5 = 10**brentq(lambda x: Tdec(m, 10**x)/.005-1, -30, -16); return dict(m=m, alpha=al, fit=f, K=K, vac=J.spread("closed")["vac"], total=J.spread()["total"], total_at_5MeV=J.spread(al=a5)["total"], amax=J.amax(), alpha_5MeV=a5)
if __name__ == "__main__":
    A = [(m, 5.6e-38/m, "pd_pantheonplus_d1", 60.) for m in (8e-14, 9e-14, 1e-13, 1.3e-13, 1.4e-13, 1.55e-13)]+[(m, 5.7e-38/m, "pd_d1", 30.) for m in (3.8e-14, 4.6e-14, 6e-14)]; out = []
    with Pool(2) as p:
        for r in p.imap(job, A): out.append(r); print(r, flush=True); json.dump(out, open(HERE+"/edges.json", "w"), indent=0, default=float)
