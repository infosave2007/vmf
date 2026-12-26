"""Choices set by hand: friction that stays constant while m falls, place and width of the switch-off window, order of the steps of A(phi)."""
from nmodes import *
import n4_pinned as n4
def constant_friction(P, al):
    """Gamma0=alpha m0 >> H. (i) removed together with m; (ii) kept through the contraction. Classical bath, k<<T; coth(k/2T) above."""
    U, I, o, n, H0, T = P.U, P.I, P.o, P.n, P.H0, P.T; m0 = U.m; G = al*m0; w = (U.off[1]-U.off[0])*P.wq; Sh = shape("quintic"); c0 = U.chi0
    zf = math.exp(brentq(lambda l: math.log((m0*Sh(np.float64(math.exp(l))))**2*w*math.exp(l)/G), math.log(1e-16), 0)); mf = m0*float(Sh(np.float64(zf)))
    out = {"Gamma_over_H0": G/H0, "m_freeze_over_H0": mf/H0, "k_l2_over_Gamma": P.kl(2)/G, "k_l2_over_T": P.kl(2)/T}
    Pl = [P.norm*P.hb*k**3/2/math.pi**2*(a*a*T/(k*k+mf*mf)+b*b*T) for k, (a, b) in zip(P.klow, P.M)]
    k = P.khi[P.khi <= P.kl(2)]; co = 1/np.tanh(np.minimum(k/2/T, 50.)); Ph = P.vac(k)*np.maximum(co*(1+k*k/(k*k+mf*mf))/2, 1.)
    out["(i) rms_total_over_chi0"] = math.sqrt(np.trapezoid(Pl, np.log(P.klow))+np.trapezoid(Ph, np.log(k)))/c0
    # (ii) overdamped diffusion of chi for k<Gamma: d<chi^2>/dt=2T/(F Gamma a^3)-2k^2/(a^2 Gamma)<chi^2>, until 3|H|+... reaches Gamma
    t, r = o["turn"], o["contr"]; p0, v0 = P.rel["p"], P.rel["v"]; a3 = math.exp(3*n); c1 = math.sqrt(U.X(U.G(p0)[0]*v0*v0/2+U.V(p0)[0]+o["R"]*math.exp(-4*n)+o["M"]/a3)); tt = []; lF = []; nn = []; Hh = []
    for s in np.linspace(0, t.t[-1], 1500): q, v, c, m_ = t.sol(s); tt.append(s/c1); lF.append(U.lnF(q, P.dl)[0]); nn.append(m_); Hh.append(abs(c)*c1/math.sqrt(3))
    ph = np.linspace(r.t[0], r.t[-1], 6000); ti = tt[-1]
    vs = np.array([math.exp(r.sol(x)[0]) for x in ph]); N_ = np.array([r.sol(x)[1] for x in ph]); dt = np.diff(ph)/np.sqrt(vs[1:]*vs[:-1]); tc = ti+np.concatenate([[0], np.cumsum(dt)])
    for x, v, m_, tm in zip(ph[1:], vs[1:], N_[1:], tc[1:]): l, lp = U.lnF(x, P.dl); tt.append(tm); lF.append(l); nn.append(m_); Hh.append(max(U.H(v*v/2+U.V(x)[0]), abs(lp*v)/2))
    lF, nn, Hh = map(np.array, (lF, nn, Hh)); step = np.concatenate([np.diff(np.array(tt[:1500])), dt]); j = int(np.argmax(Hh > G)) if (Hh > G).any() else len(Hh)-1; out["phi_mod_P_at_H=Gamma"] = float(ph[max(j-1500, 0)] % U.P)
    k = np.geomspace(1e-2*H0, min(G, P.kl(2)), 200); res = []
    e = np.exp(-(nn-n)); src = 2*T/G*np.exp(-lF)*e**3
    for q in k:
        dam = 2*q*q/G*e[:-1]**2*step; back = np.concatenate([np.cumsum(dam[:j][::-1])[::-1], [0.]]) if j else np.zeros(1)
        # exact step: source*(1-exp(-dam))/dam*exp(-remaining damping)
        s = np.where(dam[:j] > 1e-8, -np.expm1(-dam[:j])/np.maximum(dam[:j], 1e-300), 1.); res.append(P.norm*P.hb*q**3/2/math.pi**2*float(np.sum(np.sqrt(src[:-1][:j]*src[1:][:j])*step[:j]*s*np.exp(-np.minimum(back[1:], 700.)))))
    tot = np.trapezoid(res, np.log(k)); kk = P.khi[(P.khi > G) & (P.khi <= P.kl(2))]
    if len(kk) > 1: tot += np.trapezoid(P.vac(kk)/np.tanh(np.minimum(kk/2/T, 50.)), np.log(kk))
    out["(ii) rms_total_over_chi0"] = math.sqrt(tot)/c0; out["(ii) spectrum_at_l2_survives"] = bool(G < .1*P.kl(2)); return out
if __name__ == "__main__":
    out = {"constant_friction": [], "windows": []}
    for m, al in ((1e-14, 1e-20), (1e-14, 1e-18), (1e-17, 1e-6), (1e-15, 1e-14), (1e-12, 1e-18)):
        U, I = point_C(m, al); P = Point(U, I, light=True); r = dict(m=m, alpha=al, **constant_friction(P, al)); out["constant_friction"].append(r); print(r, flush=True); json.dump(out, open("n3_choices.json", "w"), indent=1, default=float)
    for off in ((31.5, 33.), (31.1, 32.6), (32.5, 34.), (31.5, 32.25), (31.5, 34.5)):
        r = {"window": off}
        try:
            U, I = point_C(1e-14, 1e-20, off=off); P = Point(U, I, light=True); r.update(P=U.P, C_fit=249*P.As/AS, H_release_over_H0=P.rel["H"]/P.H0, window_H0=float((U.off[1]-U.off[0])*P.wq*P.H0), T_over_H0=P.T/P.H0, k_l2_over_T=P.kl(2)/P.T)
            for v, kw in (("main", {}), ("two_photon", dict(law="m3")), ("two_photon+septic", dict(law="m3", kind="septic")), ("fermions+smooth", dict(law="fermi", kind="smooth"))): r[v] = P.run(**kw)[0]
        except Exception as e: r["fail"] = repr(e)[:150]
        out["windows"].append(r); print({k: v if not isinstance(v, dict) else {x: v[x] for x in ("rms_vacuum", "rms_total")} for k, v in r.items()}, flush=True); json.dump(out, open("n3_choices.json", "w"), indent=1, default=float)
    U, I = point_C(1e-14, 1e-20); o = U.cyc(I["phase"], .5, trace=True)
    out["free_wave_from_steps_of_A_no_friction_ln"] = {f"{k},m={m:g}": n4.wkb(U, I, o, m, 0., j)[0] for k, j in (("quintic", 3), ("septic", 4)) for m in (1e-17, 1e-14, 1e-11)}
    json.dump(out, open("n3_choices.json", "w"), indent=1, default=float); print(out["free_wave_from_steps_of_A_no_friction_ln"])
