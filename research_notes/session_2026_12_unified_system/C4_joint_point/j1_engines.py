"""Two noise engines on the same joint background, and the old choice of functions (V7 edge, C=249, charge 1.97) to see what changes the vacuum part."""
from jlib import *
sys.path.insert(2, os.path.join(ROOT, "C2_noise")); import nmodes as nm
nm.tune = vbg.tune
def row(U, I, dl, N1, al):
    N = Noise(U, I, dl, N1); o = dict(P=U.P, C=U.C, As=N.As, lnF_release=N.a.l0, T=N.T, W=N.W, k2_over_T=N.k2/N.T, **{f"{l}+{k}": N.total(al, l, k) for l, k in (("m", "quintic"), ("m", "septic"), ("m3", "quintic"))})
    Q = nm.Point(U, I, dl=dl, fitC=False, light=True); o["engine2_As"] = Q.As; o["engine2"] = {f"{l}+{k}": {x: v for x, v in Q.run(al=al, law=l, kind=k)[0].items() if x.startswith("rms")} for l, k in (("m", "quintic"), ("m", "septic"), ("m3", "quintic"))}; return o
def old(m, al, lab, R0, C, P0=45.):
    """fixed C and charge, P fitted"""
    sh = SHAPES[lab]; U, I, o, r = cfit.solve(FITS[BASE], m, al, sh, None, None, C=C, R0=R0, full=False); return U, I, r
if __name__ == "__main__":
    out = {}
    for m, al in ((1e-14, 1e-20), (1e-13, 1e-23)):
        U, I, o, r = bg(m, al); out[f"joint {m:g} {al:g}"] = row(U, I, r["delta"], r["N1"], al)
        V = "V7 edge, step 4 scaled with P (old variant C)"; hb = HB(2.2e16)
        U, I, r2 = old(m, al, V, 1.9742296*hb, 249.); out[f"old functions {m:g} {al:g}"] = row(U, I, .0165, r2["N1"], al)
        U, I, r3 = old(m, al, MAIN, 1.9742296*hb, 249.); out[f"smooth F, old charge {m:g} {al:g}"] = row(U, I, r["delta"], r3["N1"], al)
        for k, v in out.items(): print(k, json.dumps(slim(v)), flush=True)
    save("j1_engines.json", slim(out))
