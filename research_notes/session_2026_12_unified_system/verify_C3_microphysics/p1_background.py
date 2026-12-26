"""Variant C at own points; period from a secant search; same point with the second solver h2core; phi today for all ten fits; mass cap at both edges of alpha."""
from p0 import *
sys.path[:0] = [os.path.join(ROOT, "verify_H2_one_action_cycle"), os.path.join(ROOT, "H2_one_action_cycle")]
from vmod import tune, fits, dN, Uni, FRZ
from multiprocessing import Pool
S = fits()
def solve(st, mG, al):
    def f(P):
        U, I = tune(st, chi0=.5, m=mG/UNIT, al=al, R0=R0C, P=P, C=249., fitm=False); return U.cyc(I["phase"], .5, stopH=1e6*I["H0"])["phi_freeze"]*40/P-FRZ
    a, b = 43., 42.; fa, fb = f(a), f(b)
    for _ in range(20):
        c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = f(b)
        if abs(fb) < 1e-9: break
    return tune(st, chi0=.5, m=mG/UNIT, al=al, R0=R0C, P=b, C=249., fitm=False)
def job(a):
    kind, nm, mG, al = a; r = dict(kind=kind, set=nm, m_GeV=mG, alpha=al)
    try:
        if kind == "h2core":
            import h2core as h
            M, inf = h.calibrate(nm, fit_P=True, phi_b=1.309018009, m=mG/UNIT, alpha=al, C=249., R0=R0C, P=43.); c = .5; e = .03*c; q = []
            for j in (-2, -1, 0, 1, 2): 
                z = [M.cycle(1.309018009, c+j*e, stop_H=x*inf["H0"]) for x in (1e13, 1.)]; w = M.cycle(1.309018009, c+j*e, stop_H=1e2*inf["H0"]); q.append((z[0]["N_stop"], z[1]["N_stop"], w["phi_freeze"]))
            q = np.array(q); d = (q[0]-8*q[1]+8*q[3]-q[4])/12/e; r.update(P=M.p.P, B=M.p.B, N1=d[0], R_today=d[1]/d[0], r_shift=-d[2]/d[0]/2/math.sqrt(6))
            return r
        U, I = solve(S[nm], mG, al); d = dN(U, I, names=("radiation", "today")); o = U.cyc(I["phase"], .5, trace=True); L = o["late"]
        p, seq = I["phase"], []; R = M = 0.; c = .5
        for _ in range(5):
            z = U.cyc(p, c, R, M)
            if z.get("trap"): seq.append("trap"); break
            seq.append(z["phi_end"]-p); p, c, R, M = z["phi_end"], U.Aend, z["R_end"], z["M_end"]
        r.update(P=U.P, B=U.B, N1=d["N1"], fNL=d["fNL_rad"], R_today=d["R_today"], S=d["S_over_zeta"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6), phi_today_over_q=float(np.interp(I["N0"], L.t, L.y[0]))/U.q, phase_change_per_cycle=seq)
    except Exception as e: r["fail"] = repr(e)[:200]
    return r
if __name__ == "__main__":
    G0 = (5.96/.7)**2*HS; J = [("vbg", "pd_dovekie_d1", m, G0/m*2) for m in (.5, 5., 60., 700., 5000., 11800.)]
    J += [("h2core", "pd_dovekie_d1", m, G0/m*2) for m in (60., 5000.)]
    J += [("vbg", n, 11800., 1e-20) for n in S]+[("vbg", "pd_d1", 11800., 1e-15), ("vbg", "pd_d1", 11800., 4e-27)]
    J = J[int(sys.argv[1])::2]; out = []
    for a in J:
        r = job(a); out.append(r); print({k: (float("%.5g" % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True); save(f"p1_background_{sys.argv[1]}.json", out)
