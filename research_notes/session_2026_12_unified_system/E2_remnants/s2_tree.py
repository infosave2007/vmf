"""Continuation of the dense share from the end of the simulation to the decay (EXTRAPOLATION): merger history of matter elements by random walks (extended Press-Schechter, sigma(M) of the model) and tidal loss by arXiv:2011.07077 (remnant density 16 times the mean density of the host inside the pericentre).
Dense element: matter of halos collapsed before ln a = x0, patch density rho_p. Every infall into a host at least twice heavier: pericentre from the circularity eta; patch keeps the mass that is denser than 16 rho_host(<r_p), with M(>rho) ~ rho^-s, s from the simulation.
harsh: eta^2 uniform (isotropic), objects heavier than 1/50 of the host sink to 0.1 R, a merger of nearly equal halos (1:3) lowers the density by 4 (homologous, parabolic). mild: circularity eta (1-eta) form, no sinking, no lowering. Host: isothermal mean density (steepest) for harsh, concentration-4 NFW for mild."""
from sim import *
def walks(sp, n, rng, M):
    s2 = sp.sig(M)**2; s2 = np.minimum.accumulate(s2[::1]); o = np.argsort(-M); Mo = M[o]; S = np.maximum.accumulate(s2[o]); dS = np.diff(np.concatenate([[0], S])); return Mo, np.maximum.accumulate(np.cumsum(rng.standard_normal((n, len(S)))*np.sqrt(dS), axis=1), axis=1)
def nfw(x, c=4.): m = lambda z: np.log(1+z)-z/(1+z); return m(c*x)/m(c)/x**3
def history(sp, x0, x1, x2, rho_p, s, kind, n=12000, seed=1, dx=.1, sub=50.):
    """survival of the dense mass at the epochs x (ln a) from x1 to x2 for matter in halos at x0"""
    rng = np.random.default_rng(seed); M = np.geomspace(sp.M1*1e-2, sp.M1*1e16, 700); k = 0; Mo, R = walks(sp, n, rng, M)
    mass = lambda x: (lambda j: np.where(R[:, -1] >= 1.686*math.exp(-x), Mo[np.minimum(j, len(Mo)-1)], 0.))((R < 1.686*math.exp(-x)).sum(1))
    m0 = mass(x0); ok = m0 > .3*sp.M1; R = R[ok]; X = np.arange(x1, x2+1e-9, dx); m = mass(x1); keep = np.ones(ok.sum()); out = [(x1, 1.)]; ev = np.zeros(ok.sum())
    for x in X[1:]:
        mn = mass(x); f = mn > 2*m; q = np.where(f, m/np.maximum(mn, 1e-300), 0.); ev += f; u = rng.random(len(m))
        if kind == "harsh": eta = np.sqrt(u)
        else: eta = np.interp(u, (lambda g: 3*g**2-2*g**3)(np.linspace(0, 1, 400)), np.linspace(0, 1, 400))
        g = np.geomspace(1e-4, 1, 400); e_ = g*np.sqrt(1-2*np.log(g)); rp = np.interp(eta, e_, g)
        if kind == "harsh": rp = np.where(q > 1/sub, np.minimum(rp, .1), rp); rh = rp**-2.
        else: rh = nfw(rp)
        t = np.minimum(1, (rho_p/(16*rh*math.exp(-3*x)))**s)
        if kind == "harsh": t = np.where(q > 1/3, np.minimum(t, .25**s), t)
        keep = np.where(f, np.minimum(keep, t) if kind == "mild" else keep*t, keep); m = np.maximum(m, mn); out.append((float(x), float(keep.mean())))
    return np.array(out), float(ev.mean())
if __name__ == "__main__":
    o = {}
    for ip, end in ((0, 18.5), (1, 18.9), (2, 19.3)):
        sp = Spec(ip); 
        for x1 in (1., 2.):
            for kind in ("harsh", "mild"):
                for rp in (1.6, 1.6*math.e**-3, 1.6*math.e**-6):
                    j = abs(math.log(rp/1.6)/3)
                    if j > x1+1e-9: continue
                    h, ev = history(sp, min(j, x1), x1, 19., rp, 1., kind); g = lambda x: float(np.interp(x, h[:, 0], h[:, 1])); o["point %d from %g gen %.0f %s" % (ip, x1, j, kind)] = dict(at={str(x): g(x) for x in (1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16, 19) if x >= x1}, infalls=ev); print(ip, x1, round(j), kind, {k: round(v, 3) for k, v in o["point %d from %g gen %.0f %s" % (ip, x1, j, kind)]["at"].items()}, round(ev, 1), flush=True)
    json.dump(o, open(os.path.join(HERE, "s2_tree.json"), "w"), indent=0)
