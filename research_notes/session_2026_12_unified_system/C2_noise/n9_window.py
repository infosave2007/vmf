"""Largest alpha that passes item (3) for each m, friction law and shape, against the limits T_dec=5 MeV and T_dec=m. Background of alpha=1e-20 (noise at fixed alpha changes by about 10 percent with it)."""
from nmodes import *
from multiprocessing import Pool
CASES = {f"{l}+{k}": dict(law=l, kind=k) for l in ("m", "fermi", "m3") for k in ("quintic", "septic", "smooth")}
def lim(m, T): return 10**brentq(lambda q: math.log(tdec(10**q, m, 2.2e16)/T), -45, 5)
def job(m):
    U, I = point_C(m, 1e-20); P = Point(U, I, light=True); mG = m*2.2e16**2/MPL; r = dict(m=m, m_GeV=mG, alpha_5MeV=lim(m, 5e-3), alpha_T_equals_m=lim(m, mG))
    for c, kw in CASES.items():
        f = lambda q: math.log(P.run(al=10**q, **kw)[0]["rms_total"]/.05)
        r[c] = None if f(-32.) > 0 else 1e-6 if f(-6.) < 0 else 10**brentq(f, -32., -6., xtol=.03)
        w = None if r[c] is None else math.log10(min(r[c], r["alpha_T_equals_m"])/r["alpha_5MeV"]); r["decades:"+c] = w
    return r
def window(off):
    try: U, I = point_C(1e-14, 1e-20, off=off); P = Point(U, I, light=True); return dict(window=off, window_H0=float((U.off[1]-U.off[0])*P.wq*P.H0), **{v: P.run(**kw)[0]["rms_total"] for v, kw in (("main", {}), ("two_photon", dict(law="m3")), ("two_photon+septic", dict(law="m3", kind="septic")))})
    except Exception as e: return dict(window=off, fail=repr(e)[:100])
if __name__ == "__main__":
    out = {"alpha_max": [], "wide_windows": []}
    with Pool(2) as p:
        for r in p.imap(job, (1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11)): out["alpha_max"].append(r); print(r, flush=True); json.dump(out, open("n9_window.json", "w"), indent=0, default=float)
        for r in p.imap(window, ((31.5, 34.), (31.2, 34.), (32., 33.), (33., 34.))): out["wide_windows"].append(r); print(r, flush=True)
    json.dump(out, open("n9_window.json", "w"), indent=0, default=float)
