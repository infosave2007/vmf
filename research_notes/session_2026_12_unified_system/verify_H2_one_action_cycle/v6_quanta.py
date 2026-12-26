"""Number of quanta made by contraction plus bounce: tensors (F=1) and chi with its own F (the second is not in the builder's report)."""
import sys, json; sys.dont_write_bytecode = True
from vmod import *
S = fits(); st = S["pd_dovekie_d1"]; out = {}
def number(U, o, k, withF, depth=300., late=100.):
    """linear equation (h, p=a^3 F hdot) in three clocks; k in units of 1/a at the bounce"""
    r, b, nb = o["contr"], o["last"], o["n_end"]; lf = (lambda p: U.lnF(p, U.dl)) if withF else (lambda p: (0., 0.)); kk = k
    def bg(p):
        lv, n = r.sol(p); v = math.exp(lv); l, lp = lf(p); return v, n-nb, -U.H(v*v/2+U.V(p)[0]), l, lp
    p0 = r.t[-1]
    for p in np.linspace(r.t[0], r.t[-1], 6000):
        v, n, H, l, lp = bg(p)
        if kk*math.exp(-n) < depth*max(abs(H), abs(H+lp*v/2), 1e-300): p0 = p; break
    v, n0, H, l0, lp = bg(p0); al = kk*math.exp(-n0)
    y = [1., 0., -(H+lp*v/2)/al, -1.]
    rate = lambda y, n, l, c: (lambda e, q: [c*al/e**3/q*y[2], c*al/e**3/q*y[3], -c*al*e*q*y[0], -c*al*e*q*y[1]])(math.exp(n-n0), math.exp(l-l0))
    def f(p, y): v, n, H, l, _ = bg(p); return rate(y, n, l, 1/v)
    if p0 < r.t[-1]: y = solve_ivp(f, (p0, r.t[-1]), y, method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]
    def g(t, y): p, v, q, n = b.sol(t); return rate(y, n-nb, lf(p)[0], 1.)
    y = solve_ivp(g, (b.t[0], b.t[-1]), y, method="DOP853", rtol=1e-10, atol=1e-13).y[:, -1]
    # expansion: bounce with q as a state, then kination with N; phi=phi_end at t=0
    ph = o["phi_end"]; v0 = math.sqrt(2*(1+2*U.d0*U.xs-U.V(ph)[0]))
    def h(t, Y):
        p, v, q, n = Y[:4]; Hh = math.sin(q)*math.cos(q)/math.sqrt(3); s = math.sqrt(Hh*Hh+(al*math.exp(-(n-n0))/30)**2+v*v/6)
        return [z/s for z in [v, -3*Hh*v-U.V(p)[1], U.qd(math.cos(q)**2, v*v), Hh, *rate(Y[4:], n, lf(p)[0], 1.)]]
    e = lambda t, Y: Y[2]-1.2
    e.terminal = True
    s = solve_ivp(h, (0, 1e4), [ph, v0, 0., 0., *y], method="DOP853", rtol=1e-10, atol=1e-13, events=e); p, v, q, n = s.y[:4, -1]; y = s.y[4:, -1]
    a3 = math.exp(3*n); pi = v*a3
    def ex(N, Y):
        v = Y[1]*math.exp(-3*N); V, Vp = U.V(Y[0]); Hh = U.H(v*v/2+V); return [v/Hh, -math.exp(3*N)*Vp/Hh, *rate(Y[2:], N, lf(Y[0])[0], 1/Hh)]
    ew = lambda N, Y: math.log(kk*math.exp(-N)/U.H((Y[1]*math.exp(-3*N))**2/2+U.V(Y[0])[0])/late)
    ew.terminal = True; ew.direction = 1
    if ew(n, [p, pi]) < 0 or n < 1.5:
        if ew(n, [p, pi]) >= 0: s = solve_ivp(ex, (n, 1.5), [p, pi, *y], method="DOP853", rtol=1e-9, atol=1e-12)
        else: s = solve_ivp(ex, (n, 40), [p, pi, *y], method="DOP853", rtol=1e-9, atol=1e-12, events=ew)
        n = s.t[-1]; p = s.y[0, -1]; y = s.y[2:, -1]
    # energy of the canonical variable u=z h, z=a sqrt F: the error is of second order in (z''/z)/k^2
    Q = math.exp(n-n0)*math.exp((lf(p)[0]-l0)/2); v = s.y[1, -1]*math.exp(-3*n); V = U.V(p)[0]
    g = (U.H(v*v/2+V)+lf(p)[1]*v/2)/(kk*math.exp(-n))
    return (Q*Q*(y[0]**2+y[1]**2)+(y[2]/Q+g*Q*y[0])**2+(y[3]/Q+g*Q*y[1])**2)/4-.5
def charge(U, o, ks, F):
    n = np.array([number(U, o, k, F) for k in ks]); d = ks**4*n/2/math.pi**2; return float(np.trapezoid(d, np.log(ks))), n, d
if __name__ == "__main__":
    ks = 10.**np.arange(-2.5, .95, .1)
    U, I = tune(st, chi0=.5); U.dl = 0.; o = U.cyc(I["phase"], .5); q1, n, d = charge(U, o, ks, False)
    out["tensor"] = {"q1_over_hbar": q1, "n": n.tolist(), "log10k": np.log10(ks).tolist(), "k_peak": float(ks[d.argmax()])}; print(out["tensor"], flush=True)
    DN = 2.8588097749180634  # N_eff per rho_dark/rho_r at g*=106.75, checked in v7_est.py
    rec = json.load(open("v2_points.json"))
    for lab in "AB":
        for pt in ("E_b_2.2e16", "joint"):
            r = rec[f"{lab}:pd_dovekie_d1"][pt]; hb = (r.get("E_b", 2.2e16)/MPL)**4; out[f"dNeff:{lab}:{pt}"] = {"gravitons": DN*2*q1*hb/r["cycle"]["R"], "R": r["cycle"]["R"]}; print(lab, pt, out[f"dNeff:{lab}:{pt}"])
    # chi quanta
    cases = {"V7 itself (E_b=2.2e16, C=1)": dict(Eb=2.2e16, dl=.0104, C=1.), "V7 without tilt fit": dict(Eb=2.2e16, dl=0., C=1.), "A joint C=1": dict(Eb=rec["A:pd_dovekie_d1"]["joint"]["E_b"], dl=rec["A:pd_dovekie_d1"]["joint"]["delta"], C=1.), "B joint C=1": dict(Eb=rec["B:pd_dovekie_d1"]["joint"]["E_b"], dl=rec["B:pd_dovekie_d1"]["joint"]["delta"], C=1.),
             "E_b=2.2e16 C=225": dict(Eb=2.2e16, dl=.01043, C=225.), "E_b=2.2e16 C=249 (variant C)": dict(Eb=2.2e16, dl=.0104, C=249.), "E_b=2.2e16 C=7012 (B)": dict(Eb=2.2e16, dl=.0104, C=7012.)}
    for k, c in cases.items():
        U.C = c["C"]; U.dl = c["dl"]; ks2 = 10.**np.arange(-2.5, 1.0, .1); q, n, d = charge(U, o, ks2, True); hb = (c["Eb"]/MPL)**4
        out["chi_quanta:"+k] = {"q_over_hbar": q, "charge": q*hb, "over_tensor_q1": q/q1, "k_peak": float(ks2[d.argmax()]), "n": n.tolist()}; print(k, q, q*hb, q/q1, ks2[d.argmax()], n[::6], flush=True)
        json.dump(out, open("v6_quanta.json", "w"), indent=1, default=float)
