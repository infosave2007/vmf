"""rms of chi_0 from waves longer than l=2 of the next cycle, own chain, on the builder's grid of variant C, and the comparison with his table."""
from vn import *
from multiprocessing import Pool
KG = np.geomspace(1e-3, 30., 40); QT = {k: np.array([quench_num(p, q)[:2] for q in KG]) for k, (c, p) in LAW.items()}
def smooth_q(k, m0, W):
    """infinitely smooth end of the window, direct integration in z; units H0"""
    S_ = lambda z: math.exp(-np.logaddexp(0, 1/z-1/(1-z))) if z > 1.3e-3 else 0.
    z0 = brentq(lambda z: math.log(max(m0*S_(z), 1e-290)*W*z*z/2000), 2e-3, .45); w = lambda z: math.hypot(m0*S_(z), k); w0 = w(z0); d = (w(z0*1.000001)-w(z0/1.000001))/(2e-6*z0*W)
    y = solve_ivp(lambda t, y: [w0*y[2], w0*y[3], -w(z0-t/W)**2/w0*y[0], -w(z0-t/W)**2/w0*y[1]], (0, z0*W), [1., 0., d/2/w0/w0, -1.], method="DOP853", rtol=1e-9, atol=1e-12, max_step=z0*W/200).y[:, -1]
    return (y[0]**2+y[1]**2)/2/w0, (y[2]**2+y[3]**2)*w0/2
class Noise:
    def __init__(s, U, I, fitC=True, kmin=1e-3):
        s.U, s.I = U, I; rel = release(U, I); dl, _ = tilt(U, I, rel); s.a = a = After(U, I, rel, dl); s.H0 = H0 = a.H0; s.d = dN(U, I)
        s.As = s.d["N1"]**2*a.massless(a.pivot()); s.nm = AS/s.As if fitC else 1.; s.W = (U.off[1]-U.off[0])/rel["v"]*H0; s.T = a.T/H0; s.m0 = U.m/H0; s.k2 = a.k2()/H0
        s.kl = np.geomspace(kmin, 3, 45); s.M = np.array([a.tr(k*H0) for k in s.kl])*[1., H0]
        g = np.concatenate([[3., 6., 20., 60., 200., 1e3, 1e4], np.geomspace(1e5, s.k2, 24)]); s.kh = np.geomspace(3, s.k2, 260)
        P = [a.massless(k*H0)*s.nm for k in g]; s.Ph = np.exp(np.interp(np.log(s.kh), np.log(g), np.log(P))); s.pre = s.nm*a.hb*H0**2*np.exp(-a.l0)/2/math.pi**2
    def rms(s, al, law="m", kind="quintic", Tf=1., bath=True):
        if kind == "smooth":
            uu, vv = smooth_q(1., s.m0, s.W); Pl = s.pre*s.kl**3*(s.M[:, 0]**2*uu+s.M[:, 1]**2*vv); f = np.array([(lambda q: k*q[0]+q[1]/k)(smooth_q(k, s.m0, s.W)) if k < 1e4 else 1. for k in s.kh])
        else:
            c, p = LAW[kind]; wn = (c*s.m0/s.W**p)**(1/(p+1)); uu, vv, _ = bessel0(p); s.wn = wn; Pl = s.pre*s.kl**3*(s.M[:, 0]**2*uu/wn+s.M[:, 1]**2*vv*wn); x = s.kh/wn
            q = np.array([np.interp(np.log(np.clip(x, 1e-3, 30)), np.log(KG), QT[kind][:, i]) for i in (0, 1)]); f = np.where(x < 30, x*q[0]+q[1]/x, 1.)
        P = np.concatenate([Pl, s.Ph*f]); k = np.concatenate([s.kl, s.kh]); n = np.array([occ(q, s.m0, s.W, s.T*Tf, al, law, kind) for q in k]) if bath else 0*k; L = np.log(k); I = lambda y: math.sqrt(np.trapezoid(y, L))/s.U.chi0
        s.P, s.k, s.n = P, k, n; return dict(vacuum=I(P), thermal=I(2*n*P), total=I((1+2*n)*P), n_long=float(n[0]), product_absent=I((1+2*n)*np.concatenate([s.pre*s.kl**3*(s.M[:, 0]**2/2/s.kl+s.M[:, 1]**2*s.kl/2), s.Ph])))
CASES = {"main": {}, "two_photon": dict(law="m3"), "septic": dict(kind="septic"), "two_photon+septic": dict(law="m3", kind="septic"), "fermions": dict(law="fermi"), "fermions+septic": dict(law="fermi", kind="septic"), "time_dilation": dict(law="dil"), "cubic": dict(kind="cubic"), "neutrinos": dict(Tf=.7138), "smooth": dict(kind="smooth"), "fermions+smooth": dict(law="fermi", kind="smooth")}
def job(r):
    m, al = r["m"], r["alpha"]; U, I = solve_C(m, al); N = Noise(U, I); o = dict(m=m, alpha=al, P=U.P, r_shift=-N.d["dphi_dzeta"]/2/math.sqrt(6), R_today=N.d["R_today"], fNL=N.d["fNL_rad"], C_fit=249*N.As/AS, delta=N.a.dl, k_l2_over_T=N.k2/N.T, T_dec_over_m=None)
    for c, kw in CASES.items():
        q = N.rms(al, **kw); o[c] = q if c == "main" else q["total"]
    o["ratio_to_builder"] = {"vacuum": o["main"]["vacuum"]/r["main"]["rms_vacuum"], **{c: (o[c]["total"] if c == "main" else o[c])/r[c]["rms_total"] for c in CASES}}
    if al == 1e-20 and m == 1e-14: N2 = Noise(U, I, kmin=1e-4); q = N2.rms(al); o["kmin_1e-4_total"] = q["total"]; i = int(np.argmax(N2.P*(1+2*N2.n))); o["peak_k_over_H0"] = float(N2.k[i])
    return o
if __name__ == "__main__":
    B = [r for r in json.load(open(HERE+"/../C2_noise/n1_grid_C.json")) if "fail" not in r]; out = []
    with Pool(2) as p:
        for o in p.imap(job, B): out.append(o); print("%g %g" % (o["m"], o["alpha"]), {k: "%.4g" % v for k, v in o["main"].items()}, "r=%.4f C=%.1f x2=%.4g" % (o["r_shift"], o["C_fit"], o["k_l2_over_T"]), {k: round(v, 3) for k, v in o["ratio_to_builder"].items()}, o.get("kmin_1e-4_total"), o.get("peak_k_over_H0"), flush=True); json.dump(out, open("w3_grid.json", "w"), indent=0, default=float)
