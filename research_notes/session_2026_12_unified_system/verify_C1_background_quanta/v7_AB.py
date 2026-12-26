"""A and B at slow decay with own spectrum (V7 edge of F, C=1, P=40): E_b from A_s, delta from n_s, m from the freeze point."""
from joint import *
from multiprocessing import Pool
def Pc(kp, dl, E): T = track(40.); return (E/MPL)**4*kp**3/2/math.pi**2*modes(T, T.lnF(C=1., edge=0., dl=dl), [kp], 100., stop=T.phase)[0]
def job(a):
    lab, al, q = a; kw, E = (dict(chi0=.5, m=7.3e-11), 5.8e15) if lab == "A" else (dict(chi0=.6, f=.2, m=2.7e-11), 2.6e15); st = FITS["pd_dovekie_d1"]
    for it in range(10):
        U, I = tune(st, Eb=E, al=al, R0=q*(E/MPL)**4, P=40., C=1., phase=1.309018009, **kw); kw["m"] = U.m
        if it == 0: d = dn(U, I)
        kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); f = lambda x: 1+math.log(Pc(kp*math.e, x, E)/Pc(kp/math.e, x, E))/2-.965
        from scipy.optimize import brentq
        dl = brentq(f, .003, .016, xtol=1e-7); n = E*(2.1e-9/d["N1"]**2/Pc(kp, dl, E))**.25; ok = abs(n/E-1) < 1e-5; E = n
        if ok: break
    d = dn(U, I); o = U.cyc(1.309018009, U.chi0); T = tdec(U.m, al, E); c = chain(U, I)
    return a, dict(E_b=E, m=U.m, delta=dl, T_dec_GeV=T, T_over_m=T/(U.m*E*E/MPL), k_over_T=1.43e-4*6.3950e-30/2.348e-4*math.exp(o["n_end"]), cycles=sum(x != "trap" for x in c), **d)
if __name__ == "__main__":
    out = {}
    with Pool(2) as p:
        for a, r in p.imap(job, [(l, al, q) for l in "AB" for al, q in ((1e-20, 1.344+.0309), (1e-6, 1.344+.0309))]+[("B", 1e-20, .0361+.0309), ("A", 1e-20, .0361+.0309)]): out["%s:%g:%g" % a] = r; print(a, r, flush=True); json.dump(out, open("v7_AB.json", "w"), indent=1, default=float)
