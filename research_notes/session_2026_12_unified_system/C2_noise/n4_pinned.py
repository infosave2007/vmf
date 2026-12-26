"""Is chi pinned to A(phi) at weak damping? Homogeneous mode, WKB amplitude with F, friction and the forcing by the steps of A(phi).

y=chi-A: y''+(3H+Gamma+F'v/F) y'+m^2 y = -(A''+(3H+Gamma+F'v/F)A'). Smooth forced part: |y|=(...)/m^2 (tiny). Free part: Y=amplitude,
Y sqrt(F a^3 m) exp(int Gamma/2)=const. Sources of the free part: (a) the condensate left after the decay, (b) kinks of A(phi): a jump of the derivative number j
of A leaves a free wave of size |jump|/m^j (quintic: j=3). (c) the start of the fall of m makes no wave while m >> d ln m/dt.
Check of the WKB law against direct integration at m/H0=100-800, Gamma=0, then use at the real mass.
"""
from nmodes import *
out = {}
def track(U, I, o):
    L = o["late"]; R, M = o["R"], o["M"]
    def bg(n):
        p, pi = L.sol(n); a3 = math.exp(3*n); G, Gp = U.G(p); v = pi/a3/G; return p, v, U.H(G*v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M/a3), G, Gp
    return L, bg
def wkb(U, I, o, m, Gamma, kind_order=3):
    """free amplitude at the start of the switch-off from the two kinks of A, in units of chi_0; ln of each"""
    L, bg = track(U, I, o); at = lambda q: brentq(lambda n: L.sol(n)[0]-q, L.t[0], L.t[-1]); n1, n2, n3 = at(U.Aw[0]), at(U.Aw[1]), at(U.off[0]); out = []
    J = {"quintic": 60., "septic": 840.}["quintic" if kind_order == 3 else "septic"]
    for na in (n1, n2):
        _, v, H, _, _ = bg(na); jump = J*(abs(v)/(U.Aw[1]-U.Aw[0]))**kind_order; ns = np.linspace(na, n3, 400); t = np.trapezoid([1/bg(x)[2] for x in ns], ns)
        out.append(math.log(jump)-kind_order*math.log(m)-Gamma*t/2-(U.lnF(bg(n3)[0])[0]-U.lnF(bg(na)[0])[0])/2-1.5*(n3-na))
    return out, (n1, n2, n3)
if __name__ == "__main__":
    U, I = point_C(1e-14, 1e-20); o = U.cyc(I["phase"], .5, trace=True); H0 = I["H0"]; L, bg = track(U, I, o); rows = []
    for q in (100., 200., 400., 800.):
        m = q*H0; (l1, l2), (n1, n2, n3) = wkb(U, I, o, m, 0.)
        def f(n, Y):     # Y=(chi-A, d/dt/m), forcing written explicitly so that it is not lost in rounding
            p, v, H, G, Gp = bg(n); r = ramp(p, *U.Aw, U.S); lp = U.lnF(p)[1]; vd = -3*H*v-(U.V(p)[1]+Gp*v*v/2)/G
            g = 3*H+lp*v; return [m*Y[1]/H, (-m*Y[0]-g*Y[1]-(r[2]*v*v+r[1]*(vd+g*v))/m)/H]
        # start on the slow solution y=-(A''+g A')/m^2 (zero at the start of the window)
        s = solve_ivp(f, (n1, n3), [0., 0.], method="DOP853", rtol=1e-11, atol=1e-30); amp = math.hypot(*s.y[:, -1])
        rows.append(dict(m_over_H0=q, direct_ln=math.log(amp), wkb_ln_first_kink=l1, wkb_ln_second_kink=l2, direct_over_wkb=math.exp(math.log(amp)-l1))); print(rows[-1], flush=True)
    out["direct_vs_wkb_no_friction"] = rows; rows = []
    # real masses: smallest Gamma that keeps chi within 1e-3 chi_0 of A at the switch-off
    x0, om = I["x0"], I["om"]; n0 = L.t[0]
    for m in (1e-17, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11):
        (l1, l2), (n1, n2, n3) = wkb(U, I, o, m, 0.); F3 = U.lnF(bg(n3)[0])[0]; ns = np.linspace(I["N0"], n3, 800); t = float(np.trapezoid([1/bg(x)[2] for x in ns], ns)); t0 = 1/H0
        # condensate: energy at the decay rho~3 Gamma^2, left over exp(-Gamma t); F m^2 Y^2/2=rho a^-3; Gamma t ~ Gamma (t0+t)
        def ln_left(lG):
            G = math.exp(lG)
            # scale factor at the decay from rho_r=orr x0 a^-4=3 G^2
            la = .25*math.log(I["orr"]*x0/(3*G*G)); return .5*math.log(2*3*G*G)-math.log(m)+1.5*(la-(n3-I["N0"]))-F3/2-G*(t0+t)/2-math.log(U.chi0)
        lg = brentq(lambda q: ln_left(q)-math.log(1e-3), math.log(1e-3*H0), math.log(1e5*H0)); amin = math.exp(lg)/m
        rows.append(dict(m=m, m_over_H0=m/H0, ln_free_wave_from_kinks_without_friction=[l1, l2], Gamma_min_over_H0=math.exp(lg)/H0, alpha_min_condensate=amin, alpha_at_T_dec_5MeV=brentq(lambda q: math.log(tdec(10**q, m, 2.2e16)/5e-3), -40, 0),
                         examples={str(a): {"Gamma_over_H0": a*m/H0, "ln_condensate_left_over_chi0": ln_left(math.log(a*m))} for a in (1e-14, 1e-18, 1e-20)}))
        rows[-1]["alpha_at_T_dec_5MeV"] = 10**rows[-1]["alpha_at_T_dec_5MeV"]; print(rows[-1], flush=True)
    out["real_mass"] = rows
    # forced slow offset, the largest of A''/m^2, (F'v/F)A'/m^2 and Gamma A'/m^2=alpha A'/m, over chi_0
    v = max(bg(n)[1] for n in np.linspace(n1, n2, 50)); W = U.Aw[1]-U.Aw[0]; g = max(abs(U.lnF(p)[1]) for p in np.linspace(*U.Aw, 200))*v
    out["slow_offset_over_chi0"] = {f"{m:g},{a:g}": float((5.8*(v/W)**2+1.9*v/W*(g+a*m))/m**2) for m in (1e-17, 1e-11) for a in (1e-6, 1e-20)}
    json.dump(out, open("n4_pinned.json", "w"), indent=1, default=float)
