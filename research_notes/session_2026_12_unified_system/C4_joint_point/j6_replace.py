"""One function replaced at a time, everything solved again: edge of F, step of C, window of the mass switch-off, kind of the switch-off, friction law. Fits pd_d1 (tightest in item 2) and the main one."""
from jlib import *
from jclass import quad_pen
from w6_choices import equil
from multiprocessing import Pool
LAB = {"main": (MAIN, None), "edge 0 (V7), step 4 scaled": ("V7 edge, step 4 scaled with P (old variant C)", None), "edge 1": ("edge 1, quintic 4", None), "C step 3": ("edge 2, quintic 3", None), "C step 6": ("edge 2, quintic 6", None), "C step 8": ("edge 2, quintic 8", None), "C step ln F 8": ("edge 2, lnF quintic 8", None), "C step septic 4": ("edge 2, septic 4", None),
       "off 31.2-34": (MAIN, dict(off=(31.2, 34.))), "off 31.5-32.25": (MAIN, dict(off=(31.5, 32.25))), "off 32.5-34": (MAIN, dict(off=(32.5, 34.)))}
def job(a):
    lab, m, al, f = a; s, ex = LAB[lab]; k = dict(change=lab, m=m, alpha=al, fit=f)
    try:
        U, I, o, r = bg(m, al, f, s, extra=ex); N = Noise(U, I, r["delta"], r["N1"]); c = chain(U, I, 5)
        k.update({x: r[x] for x in ("P", "C", "R0_over_hbar", "r_shift", "fNL", "R_today")}, cycles=sum(x != "trap" for x in c), penalty_shift=quad_pen(f, r["r_shift"]), window_H0=N.W, vacuum=N.total(al, "closed", "quintic")["vacuum"], vacuum_septic=N.total(al, "closed", "septic")["vacuum"], literal=N.total(al)["total"], alpha_max_literal=aedge(N, "m", "quintic"), alpha_max_septic=aedge(N, "m", "septic"))
        if lab == "main": k.update(vacuum_cubic=N.total(al, "closed", "cubic")["vacuum"], smooth=N.total(al, "m", "smooth"), alpha_max_smooth=aedge(N, "m", "smooth", lo=-26., hi=-20.), fermi_smooth=N.total(al, "fermi", "smooth")["total"], fermi=N.total(al, "fermi", "quintic")["total"], m3=N.total(al, "m3", "quintic")["total"], constant_friction_long_and_all=equil(N, al*N.m0), bath_neutrinos=N.rms(al, Tf=.7138)["total"])
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:120]
    return k
if __name__ == "__main__":
    out = []; J = [(l, m, al, f) for m, al in ((1e-14, 1e-20), (1e-13, 1e-24)) for l in LAB for f in (("pd_d1", BASE) if l == "main" else ("pd_d1",))]+[(l, 1e-15, 1e-20, f) for l in ("C step 6", "C step 8", "C step ln F 8", "edge 1") for f in ("pd_d1", "pd_pantheonplus_d03")]
    with Pool(int(os.environ.get("NP", "2"))) as p:
        for r in p.imap(job, J): out.append(slim(r)); print(json.dumps(slim(r)), flush=True); save("j6_replace.json", out)
