"""How the region of items (1)-(9) moves with choices the brief does not fix; the four cases; channel D; one fixed pair (M_N, U^2)."""
from h1_region import *
import time
nd = Need("all"); out = {}; pen = lambda **k: m_pen(nd, **k) or float(exp(nd.lm[-1])); top = pen()
def low_edge(n, o, flav=FL, mt=None):
    """lowest m for which some alpha passes, and the alpha range common with a decade above"""
    G = np.geomspace(1.2e-15, 4e-14, 75); hit = [m for m in G if alpha_range(m, n, o, flav)]
    if not hit: return None
    m0 = hit[0]; a = alpha_range(m0*1.02, n, o, flav) or alpha_range(hit[min(1, len(hit)-1)], n, o, flav); return float(m0), a
def rep(name, n=nd, o=None, flav=FL, mt=None):
    o = {**OPT, **(o or {})}; e = low_edge(n, o, flav); t = mt or top
    if e is None: out[name] = None
    else: m0, a = e; hi = alpha_range(t*.98, n, o, flav); out[name] = dict(m_low_GeV=m0*UNIT, m_top_GeV=t*UNIT, decades_m=log(t/m0)/log(10), alpha_at_low_edge=a[:2], decades_alpha=log(a[1]/max(a[0], hi[0] if hi else a[0]))/log(10), top_open=bool(hi))
    print(name, slim(out[name]), flush=True); save("h3_variants.json", out)
if __name__ == "__main__":
    t = time.time(); rep("main")
    for l, k in (("scatter of the engine +2 percent", .049), ("scatter of the engine -2 percent", .051)): rep(l, Need("all", k))
    rep("sky fraction 1", mt=pen(fsky=1.)); rep("penalty +5 percent", mt=pen(scale=1.05)); rep("penalty -5 percent", mt=pen(scale=.95))
    for f in FL: rep("only "+f, flav=(f,))
    for k, o in {"laboratory limits 3 times stronger": dict(labf=3.), "laboratory limits 10 times stronger": dict(labf=10.), "without supernovae": dict(sn=False), "light neutrinos are Dirac (half the mass squared)": dict(mnu=.5), "neutrino mass term 10 times smaller": dict(mnu=.1), "neutrino mass term 100 times smaller": dict(mnu=.01), "M_N below 0.40 m": dict(xmax=.40), "M_N below 0.35 m": dict(xmax=.35), "M_N below 0.48 m": dict(xmax=.48), "two decades of U2": dict(dec=2.), "factor 2 in M_N": dict(fac=2.), "Gamma_min 12 percent higher": dict(gmin=1.12), "f_NL changed by the loop by 10 percent at most": dict(loop=.029), "width of N half": dict(wf=.5)}.items(): rep(k, o=o)
    # four cases
    class No(Need):                                              # no mass from neutrinos: pass only where the vacuum scatter alone passes
        def __call__(s, m): return 0. if Need.__call__(s, m) == 0 else 1e9
    rep("CASE quanta on, neutrino mass off", No("all"), dict(sn=True))
    if os.path.exists(os.path.join(D4, "b1_q0.json")):
        q = Need("q0"); print("no quanta: vacuum", q.vac, exp(q.lm[0]), exp(q.lm[-1])); mt = m_pen(q) or float(exp(q.lm[-1])); rep("CASE quanta off, neutrino mass on", q, mt=mt); v = No("q0"); mt2 = float(exp(np.interp(log(.05), np.log(v.vac), v.lm))); rep("CASE quanta off, neutrino mass off", v, mt=min(mt, mt2))
    n = No("all"); out["vacuum_scatter_5pc_at_m_GeV"] = dict(quanta_on=UNIT*float(exp(np.interp(log(.05), np.log(nd.vac), nd.lm)))); print(out["vacuum_scatter_5pc_at_m_GeV"])
    # one fixed pair
    best = []; ms = np.geomspace(8e-15, top, 45); al = np.geomspace(1e-25, 1e-16, 75)
    for f in FL:
        for M in (.6, .65, .7, .8, .9, 1., 1.2, 1.5, 1.8, 2.5, 3.5, 5., 8., 12., 20.):
            B = [[band(m, a, f, np.array([M]), nd, OPT) if M <= .45*m*UNIT and a <= al_loop(m, M/(m*UNIT)) and a <= al_block(m, M/(m*UNIT)) else None for a in al] for m in ms]
            for U2 in np.geomspace(1e-12, 1e-4, 33):
                G = np.array([[b is not None and b[0][0] <= U2 <= b[1][0] for b in r] for r in B])
                if G.any(): r = rect(ms, al, G, top); best.append((r["square"], f, M, float(U2), r))
    best.sort(key=lambda z: -z[0]); out["fixed_pair"] = [dict(square=b[0], flavour=b[1], M_N=b[2], U2=b[3], **{k: b[4][k] for k in ("m_GeV", "alpha", "decades")}) for b in best[:1]+[next(b for b in best if b[1] == f) for f in FL]]; [print(x) for x in slim(out["fixed_pair"])]; save("h3_variants.json", out); print(time.time()-t)
