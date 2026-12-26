"""Two checks. (1) shift per unit zeta and k(l=2)/T for all ten strong fits; (2) the background of three points with the builder's solver h2core."""
from nmodes import *
from multiprocessing import Pool
def one(a):
    m, al, st = a; U, I = point_C(m, al, st); o = U.cyc(I["phase"], U.chi0); d = dN(U, I, names=("radiation", "today"))
    return dict(m=m, alpha=al, set=st, P=U.P, n_end=o["n_end"], N0=I["N0"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), R_today=d["R_today"], fNL=d["fNL_rad"], S=d["S_over_zeta"], k_l2_over_T=k_ell(I)*math.exp(o["n_end"]-I["N0"])/(T0_EV/EV(I["h"])*I["H0"]))
def other(a):
    m, al = a; sys.path.insert(0, os.path.join(HERE, "..", "H2_one_action_cycle")); import h2core as h
    M, _ = h.calibrate("pd_dovekie_d1", fit_P=True, chi0=.5, m=m, alpha=al, C=249., R0=Q_C*hbar(2.2e16), P=43.6, B=1e-20, phi_b=1.309018009); r = M.cycle(1.309018009, .5); U, I = point_C(m, al); o = U.cyc(I["phase"], .5)
    p = lambda x: math.log(x["R"]); return dict(m=m, alpha=al, P=[M.p.P, U.P], n_end=[r["N_end"], o["n_end"]], lnR=[p(r), p(o)], phi_freeze=[r["phi_freeze"], o["phi_freeze"]])
def noise(a):
    m, al, st = a; U, I = point_C(m, al, st); P = Point(U, I, light=True); r = dict(m=m, alpha=al, set=st, window_H0=float((U.off[1]-U.off[0])*P.wq*P.H0), T_over_H0=P.T/P.H0, H_release_over_H0=P.rel["H"]/P.H0)
    for v, kw in (("main", {}), ("two_photon", dict(law="m3")), ("two_photon+septic", dict(law="m3", kind="septic")), ("fermions+smooth", dict(law="fermi", kind="smooth"))): r[v] = P.run(**kw)[0]["rms_total"]
    return r
if __name__ == "__main__":
    out = {"sets": [], "other_solver": [], "noise_other_sets": []}
    old = json.load(open("n7_sets.json")) if "keep" in sys.argv else None
    with Pool(2) as p:
        for r in p.imap(noise, [(m, 1e-20, s) for m in (1e-15, 1e-13) for s in ("pd_d1", "pd_pantheonplus_d03", "pd_dovekie_d03")]): out["noise_other_sets"].append(r); print(r, flush=True)
        if old: out["sets"] = old["sets"]
        for r in p.imap(one, [(m, a, s) for m, a in ((1e-14, 1e-20), (1e-11, 1e-20), (1e-12, 1e-18)) for s in NAMES if not old]): out["sets"].append(r); print(r, flush=True)
    for a in ((1e-14, 1e-20), (1e-12, 1e-18), (1e-14, 1e-6)):
        try: r = other(a)
        except Exception as e: r = dict(point=a, fail=repr(e)[:200])
        out["other_solver"].append(r); print(r, flush=True); json.dump(out, open("n7_sets.json", "w"), indent=0, default=float)
