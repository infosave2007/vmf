"""V3, consequence. Lowest alpha at which the shift from an asymmetry eta*n_B per mass state stays below 5 percent of chi_0 on a whole decade of U^2 below the laboratory limit and on M_N=0.5-0.75 GeV (tau), background of the fit pd_pantheonplus_d1. The response table of v3_source.py is used; the background depends on alpha only through the date of the release, checked by two tables at the same m."""
from v3_source import *
T = pickle.load(open(os.path.join(CACHE, "resp.pkl"), "rb")); out = []
EXP = 2.3      # fall of the envelope of the response at large mu, read from the table; above mu=150 the last octave is repeated with this fall
def shifts(d, R, al, M, u, eta):
    S = Modes.__new__(Modes); S.d = d; mu = np.sqrt(S.mu2_nu(al, M, 1., "tau")*u); c = y_of(d["m"], al, M)/M/MPL*u*eta*NB*HC3*math.exp(-3*d["dN"])/(d["h"]*H100); big = np.maximum(mu/150, 1.)**-EXP; mu = np.where(mu > 150, 75*(mu/75)**(np.log(np.maximum(mu, 151)/75) % math.log(2)/np.log(np.maximum(mu, 151)/75)), mu); l = np.log(np.maximum(mu, MUG[0])); return big*np.abs(c*(W["tau"][1]*np.interp(l, np.log(MUG), R[:, 0])+W["tau"][2]*np.interp(l, np.log(MUG), R[:, 1])))
MS = [(M, lab("tau", M)) for M in np.geomspace(.5, .75, 5)]
def worst(d, R, al, eta): return max(min(shifts(d, R, al, M, np.geomspace(t/10, t, 300), eta).max() for t in (top, top/3, top/10)) for M, top in MS)
for (m, a0, fit), R in T:
    if fit != "pd_pantheonplus_d1": continue
    R = np.asarray(R); d = make(m, a0, fit); r = dict(m_GeV=m*UNIT, table_alpha=a0)
    for eta in (.03, .1, .3, 1., 3., 10.):
        A = np.geomspace(4.8e-23/(m*UNIT), 1e-16, 60); g = [worst(d, R, a, eta) < .05 for a in A]; i = next((i for i in range(len(A)) if all(g[i:])), None); r["eta=%g" % eta] = None if i is None else float(A[i])
    out.append(r); print(r, flush=True)
json.dump(out, open(os.path.join(HERE, "v3b_edge.json"), "w"), indent=0)
