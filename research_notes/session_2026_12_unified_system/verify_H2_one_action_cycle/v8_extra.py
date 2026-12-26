"""Consequences of the chi quanta, late comparison of the resolved decay, window of B, two-loop entries for the count, heavy-phase estimates."""
import sys, json; sys.dont_write_bytecode = True
from vmod import *
from v2_points import chain
S = fits(); st = S["pd_dovekie_d1"]; out = {}; w = lambda: json.dump(out, open("v8_extra.json", "w"), indent=1, default=float); hb = lambda E: (E/MPL)**4
q = {k: v["q_over_hbar"] for k, v in json.load(open("v6_quanta.json")).items() if k.startswith("chi_quanta")}; q1 = json.load(open("v6_quanta.json"))["tensor"]["q1_over_hbar"]
# 1 resolved against averaged decay at the same H
for al in (.03, .1):
    U, I = tune(st, chi0=.5, al=al); r = [U.cyc(I["phase"], .5, stopH=1e3*I["H0"], nofluid=z) for z in (False, True)]
    out[f"resolved:{al}"] = {k: float(r[0][k]-r[1][k]) for k in ("phi_stop", "N")}|{"lnR": math.log(r[0]["R"]/r[1]["R"]), "lnM": math.log(r[0]["M"]/r[1]["M"])}; print(out[f"resolved:{al}"], flush=True)
# 2 chi quanta as a radiation component from the bounce (relativistic during kination), m refitted
for lab, kw, Eb, key in (("A 2.2e16 C=225", dict(chi0=.5), 2.2e16, "chi_quanta:E_b=2.2e16 C=225"), ("B 2.2e16 C=7012", dict(chi0=.6, f=.2, m=2.7e-11), 2.2e16, "chi_quanta:E_b=2.2e16 C=7012 (B)"),
                         ("A joint", dict(chi0=.5), 5.777e15, "chi_quanta:A joint C=1"), ("B joint", dict(chi0=.6, f=.2, m=2.7e-11), 2.474e15, "chi_quanta:B joint C=1")):
    Q = q[key]*hb(Eb); r = {"charge": Q}
    U0, I0 = tune(st, Eb=Eb, **kw); U = Uni(**{**I0["base"], "R0": Q}); r["phi_freeze_shift_without_refit"] = U.cyc(I0["phase"], U.chi0, stopH=1e6*I0["H0"])["phi_freeze"]-FRZ
    try: U, I = tune(st, Eb=Eb, **{**kw, "R0": Q}); d = dN(U, I); r.update(m=U.m, **d, N1sq_ratio=(d["N1"]/dN(U0, I0)["N1"])**2, r_shift=-d["dphi_dzeta"]/2/math.sqrt(6))
    except Exception as e: r["refit"] = "fail "+type(e).__name__+" "+str(e)[:80]
    out["with_quanta:"+lab] = r; print(lab, r, flush=True); w()
# 3 variant C at the builder's point, then with the chi quanta included; period fitted
def tuneC(R0, P):
    for _ in range(12):
        U, I = tune(st, chi0=.5, m=1e-17, R0=R0, P=P, fitm=False); f = U.cyc(I["phase"], .5, stopH=1e6*I["H0"])["phi_freeze"]; n = f*40/FRZ
        if abs(n-P) < 1e-8: break
        P = n
    return U, I
for lab, R0 in (("4 scalars", 4*q1*hb(2.2e16)), ("4 scalars and chi quanta (C=249)", (4*q1+q["chi_quanta:E_b=2.2e16 C=249 (variant C)"])*hb(2.2e16))):
    r = {"R0": R0}
    try:
        U, I = tuneC(R0, 50.8 if "chi" not in lab else 45.); d = dN(U, I); c = chain(U, I, 5); r.update(P=U.P, **d, last=c[-1], gravitons=2.8579*2*q1*hb(2.2e16)/U.cyc(I["phase"], .5, stopH=1e6*I["H0"])["R"])
    except Exception as e: r["fail"] = type(e).__name__+" "+str(e)[:80]
    out["C:"+lab] = r; print(lab, r, flush=True); w()
# 4 window of B in theta0 at f=0.2 and in f: own shift
for f, th in ((.2, 2.4), (.2, 2.5), (.2, 2.7), (.2, 2.9), (.2, 3.0), (.2, 3.1), (.1, 3.0), (.3, 2.2), (.3, 2.5)):
    U, I = tune(st, chi0=f*th, f=f, m=5e-11 if f < .3 else 2.4e-11); d = dN(U, I, names=("radiation", "today")); out[f"B:f={f},theta0={th}"] = {**d, "r_shift": -d["dphi_dzeta"]/2/math.sqrt(6), "m": U.m}
    print(f, th, out[f"B:f={f},theta0={th}"]["r_shift"], d["R_today"], d["fNL_rad"], d["N1"], flush=True); w()
