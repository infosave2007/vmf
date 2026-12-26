"""Convergence of f_NL, energy balance with fully resolved decay, chi_0=1 for the quadratic W, robustness, hidden tuning, analytic shift."""
import sys, json, copy; sys.dont_write_bytecode = True
from vmod import *
from v2_points import chain
S = fits(); out = {}; st = S["pd_dovekie_d1"]; w = lambda: json.dump(out, open("v3_robust.json", "w"), indent=1, default=float)
P = {"A": dict(chi0=.5), "B": dict(chi0=.6, f=.2, m=2.714e-11)}
# 1 switch and step convergence
for lab in P:
    for msw in (30., 100., 200., 1000., 3000.):
        U, I = tune(st, **{**P[lab], "msw": msw}); r = dN(U, I, names=("radiation", "today")); out[f"conv:{lab}:{msw:.0f}"] = {"m": U.m, **r}; print(lab, msw, r, flush=True)
    for h in (.01, .06):
        U, I = tune(st, **P[lab]); out[f"step:{lab}:{h}"] = dN(U, I, h, ("radiation", "today"))
w()
# 2 fully resolved decay at large Gamma/m: energy bookkeeping and comparison with the averaged branch
for al in (.03, .1):
    U, I = tune(st, chi0=.5, al=al); a = U.cyc(I["phase"], .5, stopH=1e3*I["H0"]); b = U.cyc(I["phase"], .5, stopH=1e3*I["H0"], nofluid=True); f = b["field"]
    # d(rho a^3)=-p d(a^3): integrate p over the resolved run by a fine quadrature
    q = U.cyc(I["phase"], .5, nofluid=True, trace=True, stopH=1e3*I["H0"])["field"]; n = np.linspace(q.t[0], q.t[-1], 400001); Y = q.sol(n)
    a3 = np.exp(3*n); V = np.array([U.V(x)[0] for x in Y[0]]); m = np.array([U.mass(x)[0] for x in Y[0]]); v = Y[1]/a3; ww = Y[3]/a3; K = v*v/2+ww*ww/2; pot = V+m*m*Y[2]**2/2; rr = Y[4]*np.exp(-4*n)
    rho = K+pot+rr+Y[5]/a3; p = K-pot+rr/3; dlt = np.log(rho[-1]/rho[0])+3*np.trapezoid(1+p/rho, n)
    out[f"resolved_decay:Gamma/m={al}"] = {"phi_freeze_averaged_minus_resolved": a["phi_freeze"]-b["phi_freeze"], "lnR_diff": math.log(a["R"]/b["R"]), "lnM_diff": math.log(a["M"]/b["M"]), "continuity_ln_rho": dlt, "efolds": float(n[-1]-n[0])}; print(out[f"resolved_decay:Gamma/m={al}"], flush=True)
w()
# 3 quadratic W at the edge chi_0<=1
for c in (.7, .8, .9, 1.):
    U, I = tune(st, chi0=c, m=2e-11); r = dN(U, I); out[f"A:chi0={c}"] = {**r, "r_shift": -r["dphi_dzeta"]/2/math.sqrt(6), "m": U.m}; print(c, out[f"A:chi0={c}"], flush=True)
w()
# 4 changes of the new functions: m refitted or not
ch = {"on-0.5": dict(on=(1.5, 5.5)), "on+0.5": dict(on=(2.5, 6.5)), "off-0.5": dict(off=(31., 32.5)), "off+0.3": dict(off=(31.8, 33.3)), "off+0.5": dict(off=(32., 33.5)), "off+1": dict(off=(32.5, 34.)), "off+2": dict(off=(33.5, 35.)), "off+3": dict(off=(34.5, 36.)), "A-0.5": dict(Aw=(25.5, 30.5)), "A+0.5": dict(Aw=(26.5, 31.5)),
      "A+2": dict(Aw=(28., 33.)), "cubic": dict(kind="cubic"), "septic": dict(kind="septic"), "alpha*10": dict(al=1e-5), "alpha*0.1": dict(al=1e-7)}
for lab in P:
    U0, I0 = tune(st, **P[lab])
    for k, d in ch.items():
        row = {}
        for fit in (True, False):
            try:
                if fit: U, I = tune(st, **{**P[lab], **d}); t = dN(U, I, names=("radiation", "today")); row["R_today"], row["fNL"], row["dphi_dzeta"] = t["R_today"], t["fNL_rad"], t["dphi_dzeta"]
                else: U, I = Uni(**{**I0["base"], **d}), I0
                c = chain(U, I); row["refit" if fit else "frozen_numbers"] = {"last": c[-1], "m": U.m}
            except Exception as e: row["refit" if fit else "frozen_numbers"] = "fail "+type(e).__name__+str(e)[:60]
        out[f"{lab}:{k}"] = row; print(lab, k, row, flush=True)
    for q in (.5, .8, 1.25, 2.):
        U = Uni(**{**I0["base"], "m": U0.m*q}); 
        try: c = chain(U, I0)
        except Exception as e: c = ["fail "+type(e).__name__]
        out[f"{lab}:m*{q}"] = c[-1]; print(lab, "m*", q, c[-1], flush=True)
    for q in (.8, .9, 1.1, 1.2):
        r = {}
        try: c = chain(U0, I0, 3, chi=U0.chi0*q); r["start_displaced"] = c
        except Exception as e: r["start_displaced"] = "fail "+type(e).__name__
        U = Uni(**{**I0["base"], "Aend": U0.chi0*q})
        try: c = chain(U, I0, 4); r["A_end_changed_phi_freeze"] = [x[1] if x != "trap" else x for x in c]
        except Exception as e: r["A_end_changed_phi_freeze"] = "fail "+type(e).__name__
        out[f"{lab}:chi*{q}"] = r; print(lab, "chi*", q, r, flush=True)
    w()
