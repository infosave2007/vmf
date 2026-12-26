"""Edges of item 3 for the tight fits near the narrow window of the main functions, with the background solved at the edge itself.
parts: lit (Gamma=alpha m, quintic), vac (upper mass where the vacuum part alone reaches 5 percent), sept (Gamma=alpha m, septic)."""
from jlib import *
from multiprocessing import Pool
D1 = [f for f in sorted(FITS) if f.endswith("d1")]
def lit(a):
    kind, m, f = a; al = {"quintic": 2e-24, "septic": 1.5e-23}[kind]
    for i in range(3):
        U, I, o, r = bg(m, al, f, full=False); N = Noise(U, I, r["delta"], r["N1"]); e = aedge(N, "m", kind)
        if e is None or abs(math.log(e/al)) < .02: break
        al = e
    l5, st, up = strip(m); v = N.total(l5, "m", kind); return dict(kind=kind, m=m, fit=f, alpha_item3=e, alpha_5MeV=l5, alpha_strict=st, alpha_T_eq_m=up, decades_literal=None if e is None else math.log10(e/l5), decades_strict=None if e is None else math.log10(e/st), spread_at_5MeV_edge=v["total"], vacuum=v["vacuum"], P=float(U.P), T_release_over_H0=N.T, window_H0=N.W)
def vac(f):
    al = 1e-20; g = lambda x: (lambda q: math.log(Noise(q[0], q[1], q[3]["delta"], q[3]["N1"]).total(al, "closed", "quintic")["vacuum"]/.05))(bg(10**x, al, f, full=False)); a, b = -13.05, -12.8; fa, fb = g(a), g(b)
    for _ in range(6):
        c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = g(b)
        if abs(fb) < 1e-3: break
    return dict(fit=f, m_vacuum_5pc=10**b, resid=fb)
if __name__ == "__main__":
    out = {"edges": [], "vacuum": []}; J = [("quintic", m, f) for m in (1.5e-14, 2.2e-14, 3e-14, 4e-14, 6e-14, 8e-14, 1e-13, 1.2e-13) for f in D1]+[("septic", m, f) for m in (3e-15, 1e-14, 3e-14, 1e-13, 4e-13) for f in ("pd_d1", "pd_pantheonplus_d1")]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(vac, D1): out["vacuum"].append(r); print(r, flush=True)
        for r in p.imap(lit, J): out["edges"].append(slim(r)); print(json.dumps(slim(r)), flush=True); save("j5_edges.json", out)
