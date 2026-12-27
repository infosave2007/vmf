"""Check of the noise engine: without phi quanta and with; against own.spread and the numbers of verify_D1 (relic-neutrino mass) and verify_D3."""
from dj import *
import time
out = []
for m, f, q in ((1e-14, "pd_d1", 0.), (1e-14, "pd_pantheonplus_d1", QPHI)):
    t = time.time(); J = joint(m, 1e-21, f, q); t1 = time.time(); J.noise_setup(); a = J.spread("closed")["vac"]; N = Noise(J); t2 = time.time(); r = {str(mu): N.spread(mu) for mu in (0., .1, 1., 10.)}; r["const 1"] = N.spread(1., True); out.append(dict(m=m, fit=f, q_phi=q, P=J.P, C=J.C, r_shift=J.r, own_massless=a, scatter=r, T_rel=J.Tr_H0, efolds=J.nr-J.N0, k2=N.k2, seconds=[t1-t, t2-t1, time.time()-t2])); print(out[-1], flush=True)
save("a1_check.json", out)
