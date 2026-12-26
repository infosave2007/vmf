"""A and B at E_b=2.2e16 and at the joint point where the amplitude closes with C=1; six cycles; C at the builder's point."""
import sys, json; sys.dont_write_bytecode = True
from vmod import *
S = fits(); AS = 2.1e-9; out = {}
num = lambda o: {k: float(v) for k, v in o.items() if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)}
def chain(U, I, n=6, phi=None, chi=None):
    p, c, R, M, rows = phi or I["phase"], chi or U.chi0, 0., 0., []
    for _ in range(n):
        o = U.cyc(p, c, R, M)
        if o.get("trap"): rows.append("trap"); break
        rows.append([o["phi_end"]-I["phase"], o["phi_freeze"]]); p, c, R, M = o["phi_end"], U.Aend, o["R_end"], o["M_end"]
    return rows
if __name__ == "__main__":
    for lab, kw in (("A", dict(chi0=.5)), ("B", dict(chi0=.6, f=.2, m=3.8e-11))):
        for nm in ("pd_dovekie_d1", "pd_d1", "pd_union3_d1", "pd_dovekie_d03"):
            def at(E, nm=nm, kw=kw):
                U, I = tune(S[nm], Eb=E, **kw); o = U.cyc(I["phase"], U.chi0); return U, I, o
            U, I, o = at(2.2e16); s = spectrum(U, I, o); d = dN(U, I)
            r = {"E_b_2.2e16": {**s, **d, "m": U.m, "C_needed": d["N1"]**2*s["P"]/AS, "chain": chain(U, I), "cycle": num(o)}}
            if nm in ("pd_dovekie_d1", "pd_d1"):
                def g(l):
                    U, I, o = at(math.exp(l)); return math.log(spectrum(U, I, o)["P"]*d["N1"]**2/AS)
                E = math.exp(brentq(g, math.log(1e15), math.log(1.2e16), xtol=1e-5)); U, I, o = at(E); s = spectrum(U, I, o); d2 = dN(U, I)
                r["joint"] = {"E_b": E, **s, **d2, "A_s": d2["N1"]**2*s["P"], "m": U.m, "m_GeV": U.m*E**2/MPL, "chain": chain(U, I), "cycle": num(o)}
            out[f"{lab}:{nm}"] = r; print(lab, nm, json.dumps(r, default=float), flush=True)
            json.dump(out, open("v2_points.json", "w"), indent=1, default=float)
