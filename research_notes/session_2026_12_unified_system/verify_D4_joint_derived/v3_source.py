"""V3 table. Shift of chi at the next bounce, in chi_0, for a helicity asymmetry of relic neutrinos equal to the baryon density today (2.5e-7 per cm^3 per mass state); the allowed asymmetry. The shift is linear in the source: response R_i(mu) of the background to the mass state i is tabulated once per background, then scaled with y U^2/M_N. Backgrounds: fits pd_pantheonplus_d1 (largest scatter) and pd_d03; the response oscillates with mu, so the grid is dense; check of the first by two quadratures."""
from v4_limits import *
from multiprocessing import Pool
MUG = np.concatenate([[1e-3], np.geomspace(.02, 1, 25)[:-1], np.geomspace(1, 200, 330)])      # the response oscillates in mu with a period of a few percent
def response(d):
    """all mu at once, two mass states; blocks of similar mu"""
    S = Modes(d); q = P0*math.exp(-d["dN"]); H = CubicSpline(d["p"], S.H); o = []
    for g in np.array_split(MUG, 9):
        z = len(g)
        def rhs(p, y): lv, n, _, l = S.sp(p); v = math.exp(lv); a = math.exp(n); h = float(H(p)); k = math.exp(3*n+l); y = y.reshape(4, z); s = math.exp(l/2)*h; w = [s*(q/a)*x*x/((q/a)**2+x*x)**1.5 for x in MI[1:]]; m2 = S.mass(n, g*g)*k; return np.concatenate([y[1]/k/v, (-m2*y[0]-w[0])/v, y[3]/k/v, (-m2*y[2]-w[1])/v])
        r = solve_ivp(rhs, (d["p"][0], d["p"][-1]), np.zeros(4*z), method="DOP853", rtol=1e-8, atol=1e-16, max_step=.05).y[:, -1].reshape(4, z); o.append(np.array([r[0], r[2]]).T)
    return np.concatenate(o)*math.exp(-d["lF"][0]/2)/.5
def job(a):
    d = make(*a); return a, response(d).tolist()
def shift(d, R, al, M, U2, f, dn=NB):
    S = Modes.__new__(Modes); S.d = d; mu = math.sqrt(S.mu2_nu(al, M, U2, f)); c = y_of(d["m"], al, M)/M/MPL*U2*dn*HC3*math.exp(-3*d["dN"])/(d["h"]*H100); i = [np.interp(math.log(max(mu, MUG[0])), np.log(MUG), np.asarray(R)[:, k]) for k in (0, 1)]; return c*(W[f][1]*i[0]+W[f][2]*i[1]), mu
if __name__ == "__main__":
    P = [(1e-14, 2.5e-23), (1e-14, 1.7e-20), (3e-13, 6.5e-22), (1e-11, 2.5e-23), (1e-11, 1.7e-20)]
    with Pool(int(os.environ.get("NP", "2"))) as p: T = p.map(job, [(*x, f) for x in P for f in ("pd_pantheonplus_d1", "pd_d03")], chunksize=1)
    d = make(1e-14, 2.5e-23, "pd_pantheonplus_d1"); S = Modes(d); pickle.dump(T, open(os.path.join(CACHE, "resp.pkl"), "wb")); out = dict(mu=MUG.tolist(), response=[dict(m=a[0], alpha=a[1], fit=a[2], R=R) for a, R in T], check=dict(table=shift(d, T[0][1], 2.5e-23, .7, 2e-8, "tau"), direct=S.shift(2.5e-23, .7, 2e-8, "tau")), rows=[]); print(out["check"])
    for (m, al, fit), R in T:
        d = make(m, al, fit)
        for f in ("tau", "mu", "e"):
            if fit != "pd_pantheonplus_d1" and f != "tau": continue
            for M in (.5, .7, .89, 1.5, 5.):
                if M > .45*m*UNIT: continue
                for U2 in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
                    if U2 > lab(f, min(M, 1.5))*1.01: continue
                    x, mu = shift(d, R, al, M, U2, f); out["rows"].append(dict(m_GeV=m*UNIT, alpha=al, fit=fit, flavour=f, M=M, U2=U2, mu=mu, shift_at_baryon_density=x, allowed_asymmetry_over_baryons=.05/abs(x)))
    out["decade"] = []
    for (m, al, fit), R in T:                                 # the rule asks for a decade of U^2: largest shift inside the best decade
        d = make(m, al, fit)
        for M in (.5, .6, .75, 1.5):
            if M > .45*m*UNIT: continue
            top = lab("tau", M); g = np.geomspace(1e-11, top, 1500); x = np.array([abs(shift(d, R, al, M, u, "tau")[0]) for u in g]); n = int(round(math.log(10)/math.log(g[1]/g[0]))); hi = x[-n-1:].max(); out["decade"].append(dict(m_GeV=m*UNIT, alpha=al, fit=fit, M=M, U2_top=top, largest_shift_in_top_decade=float(hi), allowed_asymmetry_over_baryons_top_decade=float(.05/hi), median_shift_in_top_decade=float(np.median(x[-n-1:])), largest_over_all_U2=float(x.max()))); print(out["decade"][-1])
    json.dump(out, open(os.path.join(HERE, "v3_source.json"), "w"), indent=0, default=float)
    for r in out["rows"][:0]: print({k: (v if isinstance(v, str) else float("%.3g" % v)) for k, v in r.items()})
