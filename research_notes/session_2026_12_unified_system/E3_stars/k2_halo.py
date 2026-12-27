"""Star growth in an isolated self-gravitating halo with the kinetic model of k1_kinetic: NFW-like cloud, v^2=M/R=1, so M=R=m v R. Time in units of tau=0.047 (R/v)(R m v)^3/ln(R m v). direct=1 adds the capture with ejection (extrapolated fit)."""
import sys, json, os, time; sys.dont_write_bytecode = True
import k1_kinetic as k; from k1_kinetic import *
def cloud(R, c, core): r = np.geomspace(.02, 80*R, 280); x = np.sqrt(r*r+core**2)*c/R; rho = 1/x/(1+x)**2*np.exp(-np.minimum((r/R)**4, 40))+1e-22/(1+(r/R)**4); return r, rho*R/(4*math.pi*np.sum(weights(r)*rho))
def go(R, c, direct, seed=2., tmax=1e8, nq=200, eps=.015, nmax=60000):
    r, rho = cloud(R, c, 1.5*2.7/seed); h = Halo(r, rho, seed, 0., nq=nq); h.direct = direct; tau = .047*R**4/math.log(R); H = h.run(tmax*tau, eps=eps, nmax=nmax); E = abs(h.E0); g = np.geomspace(1e-6, tmax, 57); M = np.interp(np.log(g*tau), np.log(H[:, 0]), H[:, 1], right=np.nan); return dict(R=R, c=c, direct=direct, seed=seed, E0_over_half_Mv2=E/(.5*R), M_limit=(E/GAM)**(1/3), t_over_tau=g.tolist(), M=M.tolist(), x_E=(GAM*M**3/E).tolist(), dE_rel=(H[-1, 3]-h.E0-H[:, 4][-1]*0)/E, M_direct=h.Mdir, steps=len(H)*10, gas_end=h.gas())
if __name__ == "__main__":
    out = []
    for R, c, d, sd in ((1400, 5, 0, 2), (1400, 10, 0, 2), (1400, 30, 0, 2), (1400, 10, 0, 4), (300, 10, 0, 2), (6000, 10, 0, 2), (1400, 5, 1, 2), (1400, 10, 1, 2), (1400, 30, 1, 2), (300, 10, 1, 2), (6000, 10, 1, 2)):
        t = time.time(); o = go(R, c, d, sd); out.append(o); p = lambda y: "%.2f" % y; I = [np.argmin(abs(np.log(np.array(o["t_over_tau"])/z))) for z in (1e-4, 1e-2, .1, 1, 10, 1e3, 1e6)]; print(R, c, d, sd, "E/(Mv2/2) %.2f Mlim %.1f" % (o["E0_over_half_Mv2"], o["M_limit"]), "M:", *[p(o["M"][i]) for i in I], "xE:", *[p(o["x_E"][i]) for i in I], "direct %.1f dE %.3f steps %d %.0fs" % (o["M_direct"], o["dE_rel"], o["steps"], time.time()-t), flush=True)
        json.dump(out, open("k2_halo.json", "w"), indent=0)
