"""Two mechanisms for chi_0. M1: start at the hilltop of a periodic W. M2: symmetry phi->phi+P, chi->chi+c with W=F m(phi)^2 (chi-eps phi)^2/2 and no function A(phi)."""
from common import *
import vbg, inspect, textwrap
class Mix(Uni):
    """chi is measured from eps*P*(cycle number); the minimum of W is at eps*phi at every phi; friction acts on chi-eps phi"""
    eps = 0.
    def A(s, p): return s.eps*p
    def eqs(s, H, p, v, c, w):
        V, Vp = s.V(p); l, lp = s.lnF(p); F = math.exp(l); m, mp = s.mass(p); y = c-s.A(p); g = s.al*m; yd = w-s.eps*v
        Wp = F*(lp*m*m+2*m*mp)*y*y/2-F*m*m*y*s.eps-F*g*yd*s.eps
        return V+F*m*m*y*y/2, F, g, m, -3*H*v-Vp-Wp+lp*F*w*w/2, -(3*H+lp*v)*w-g*yd-m*m*y
    def G(s, p):
        if p % s.P > s.off[1]: return 1., 0.
        l, lp = s.lnF(p); F = math.exp(l); return 1+F*s.eps**2, F*lp*s.eps**2
src = textwrap.dedent(inspect.getsource(Uni.cyc)); REP = [("h = F*g*w*w", "h = F*g*(w-s.eps*v)**2", 1), ("s.u(y[2])[0]", "s.u(y[2]-s.A(y[0]))[0]", 1), ("(w+1.5*H*y[2])**2/2", "(w-s.eps*v+1.5*H*(y[2]-s.A(y[0])))**2/2", 1), ("*y[2]**2/2)*m/", "*(y[2]-s.A(y[0]))**2/2)*m/", 1),
       # average over the oscillation: a^3(phidot+eps F chidot) and phi+eps F y are smooth, the raw phidot is not
       ("z = [y[0], y[1], y[4], y[5], 0.]", "z = [y[0]+s.eps*F*(y[2]-s.A(y[0])), y[1]+s.eps*F*w*a3, y[4], y[5], 0.]", 1)]
for a, b, n in REP:
    assert src.count(a) == n, (a, src.count(a)); src = src.replace(a, b)
ns = dict(vars(vbg)); exec(src, ns); Mix.cyc = ns["cyc"]
def release(U, o):
    """chi after the mass is off: a^3 F chidot is conserved; returns chi at release and the drift to the next bounce"""
    L, T, Cn = o["late"], o["turn"], o["contr"]; n = L.t[-1]; p, pi = L.y[:, -1]; G = 1+math.exp(U.lnF(p)[0])*U.eps**2; v = pi*math.exp(-3*n)/G; l0 = U.lnF(p)[0]; w0 = U.eps*v; q = []
    c1 = v/T.y[1, 0]
    for t in np.linspace(0, T.t[-1], 4000): a, vv, c, nn = T.sol(t); q.append((a, w0*math.exp(-3*(nn-n)-(U.lnF(a)[0]-l0))/(vv*c1)))
    for a in np.linspace(Cn.t[0], Cn.t[-1], 4000): lv, nn = Cn.sol(a); q.append((a, w0*math.exp(-3*(nn-n)-(U.lnF(a)[0]-l0)-lv)))
    q = np.array(q); return U.eps*p, float(np.trapezoid(q[:, 1], q[:, 0]))
def m2(mG, al, target=.5):
    """target displacement 0.5 is a choice (the declared chi_0); eps follows from it, P is fitted to the freeze point"""
    vbg.Uni = Mix; P = 41.7; Mix.eps = target/(.79*P); dr = 0.; ch = -.2
    try:
        for it in range(25):
            U, I = tune(ST, chi0=ch, m=mG/UNIT, al=al, R0=R0C, P=P, C=CC, fitm=False); o = U.cyc(I["phase"], ch, trace=True); f = U.cyc(I["phase"], ch, stopH=1e6*I["H0"])["phi_freeze"]
            a, d = release(U, o); c2 = a+d-U.eps*U.P; n = f*40/FRZ; disp = c2-U.eps*f; err = abs(n-P)+abs(c2-ch)+abs(abs(disp)-target); P, ch = n, c2; Mix.eps *= target/abs(disp)
            if err < 1e-8: break
        r = dict(m_GeV=mG, alpha=al, eps=U.eps, step_per_cycle=U.eps*U.P, P=P, chi_start=ch, displacement=disp, drift_after_release=d, iterations=it, B=U.B)
        D = dN(U, I, names=("radiation", "today")); r.update(R_today=D["R_today"], fNL=D["fNL_rad"], S=D["S_over_zeta"], N1=D["N1"], r_shift=-D["dphi_dzeta"]/2/math.sqrt(6))
        for c0 in ((ch, ch*1.8, ch*.2, ch-2.) if mG in (200., 2e3) else (ch-2.,)):          # very different first values; matter and radiation carried on
            ph, c, seq = I["phase"], c0, []
            for k in range(6):
                o = U.cyc(ph, c, trace=True)
                if "phi_end" not in o: seq.append("no return"); break
                a, d = release(U, o); c = a+d-U.eps*U.P; ph = o["phi_end"]; seq.append((c, ph))
            r[f"chain_from_displacement_{c0-U.eps*f:.3f}"] = seq
    finally: vbg.Uni = Uni
    return r
def m1(mG, al, f=.16):
    out = []
    for d in (.5, .2, .05, 1e-2, 1e-3, 1e-5):
        try:
            U, I = tuneC(mG/UNIT, al, chi0=math.pi*f-d*f, f=f); D = dN(U, I, names=("radiation", "today")); H = slices(I)
            # own stencil proportional to the distance from the top
            c0 = U.chi0; hh = .1*d*f; q = [U.cyc(I["phase"], c0+j*hh, stopH=H["radiation"])["N"] for j in (-2, -1, 0, 1, 2)]; n1 = (q[0]-8*q[1]+8*q[3]-q[4])/12/hh; n2 = (-q[0]+16*q[1]-30*q[2]+16*q[3]-q[4])/12/hh**2
            out.append(dict(delta_over_f=d, N1=n1, N1_times_delta=n1*d*f, fNL=5/6*n2/n1**2, R_today=D["R_today"], sigma_needed=4.6e-5/n1, sigma_over_delta=4.6e-5/n1/(d*f)))
        except Exception as e: out.append(dict(delta_over_f=d, fail=repr(e)[:100]))
        print(out[-1], flush=True)
    return out
if __name__ == "__main__":
    out = {"M2": []}
    for a in ((2., 2.43e-21), (20., 2.59e-21), (200., 2.67e-21), (600., 2.7e-21), (2e3, 2.73e-21)):
        r = m2(*a); out["M2"].append(r); print(json.dumps(r, default=float), flush=True)
        save("c5_chi0.json", out)
    out["M1"] = m1(200., 2.67e-21); save("c5_chi0.json", out)
