"""Pinned phase chi=A(phi) and other sources, own integration (time clock, canonical variable Y=sqrt(F a^3)(chi-A))."""
from vn import *
def track(m, al):
    U, I = solve_C(m, al); o = U.cyc(I["phase"], .5, trace=True); H0 = I["H0"]; L = o["late"]; ns = np.linspace(L.t[0], L.t[-1], 6000); R, M = o["R"], o["M"]; rows = []
    for n in ns:
        p, pi = L.sol(n); a3 = math.exp(3*n); G, Gp = U.G(p); v = pi/a3/G; rows.append((n, p, v/H0, U.H(G*v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M/a3)/H0))
    n, p, v, H = np.array(rows).T; t = np.concatenate([[0], np.cumsum((1/H[1:]+1/H[:-1])/2*np.diff(n))]); return U, I, o, n, p, v, H, t
def direct(U, n, p, v, H, t, q, g):
    """envelope form: chi-A forced by -(d^2A+(3H+G+F'v/F)dA); Y''+(q^2-...)Y=S. Integrated in t from A-window start to the start of the mass fall"""
    from scipy.interpolate import CubicSpline as CS
    j = (t > np.interp(U.Aw[0], p, t)-.05); P = CS(t[j], p[j]); N = CS(t[j], n[j]); Vv = P.derivative(); Vd = Vv.derivative(); a, b = np.interp(U.Aw[0], p, t), np.interp(U.off[0], p, t)
    lf = lambda x: U.lnF(float(P(x)))[0]+3*float(N(x)); l0 = lf(a); h = 1e-4
    def f(x, y):
        ph = float(P(x)); vv = float(Vv(x)); r = vbg.ramp(ph, *U.Aw, U.S); A1, A2 = r[1]*vv, r[2]*vv*vv+r[1]*float(Vd(x)); k = U.lnF(ph)[1]*vv+3*float(N(x, 1))+g; return [q*y[1], -q*y[0]-k*y[1]-(A2+k*A1)/q]
    s = solve_ivp(f, (a, b), [0., 0.], method="DOP853", rtol=1e-10, atol=1e-30, max_step=.3/q*3).y[:, -1]
    J = 60*(float(Vv(a))/(U.Aw[1]-U.Aw[0]))**3/q**3; pred = math.log(J)-(lf(b)-l0)/2-g*(b-a)/2; return .5*math.log(s[0]**2+s[1]**2), pred
if __name__ == "__main__":
    out = {}; U, I, o, n, p, v, H, t = track(1e-14, 1e-20); H0 = I["H0"]
    out["direct_and_formula_ln_in_units_of_chi0"] = [dict(m_over_H0=q, Gamma_over_H0=g, direct=x, formula=y) for q, g in ((150., 0.), (500., 0.), (150., 1.), (500., 1.)) for x, y in [direct(U, n, p, v, H, t, q, g)]]; print(out)
    q0 = direct(U, n, p, v, H, t, 500., 0.)[1]; tb = np.interp(U.off[0], p, t); tn = np.interp(I["N0"], n, t); out["time_from_today_to_mass_fall_H0"] = float(tb-tn); rows = []
    for m in (1e-17, 1e-14, 1e-11):
        q = m/H0; free = q0-3*math.log(q/500.); lF = U.lnF(U.off[0]+1e-9)[0]; nb = np.interp(U.off[0], p, n); X0 = o["X0"]
        # condensate: X0 exp(-Gamma t)=F a^3 m^2 Y^2/2 (adiabatic invariant; m equal at both ends)
        lnY = lambda G: .5*(math.log(2*X0)-lF-3*nb)-math.log(m)-G*(tb+(tb-tn)*0+1.)/2-math.log(.5)
        G = brentq(lambda G: lnY(G)-math.log(1e-3), 0, 1e4); rows.append(dict(m=m, ln_free_wave_over_chi0=free, Gamma_min_over_H0=G, alpha_min=G*H0/m)); print(rows[-1])
    out["real_mass"] = rows
    # other sources
    hb = (E0/MPL)**4; rel = release(U, I); a = After(U, I, rel, .0096); k = a.k2()*math.exp(rel["n"]); keep = U.lnF; U.lnF = lambda p, dl=0.: (0., 0.); aa = After(U, I, rel, 0.); out["tensor_power_l2"] = 8*aa.massless(aa.k2()); U.lnF = keep
    out["k3_at_bounce_l2"] = (a.k2()*math.exp(rel["n"]-a.nb))**3; out["thermal_scalar_over_phi_kinetic"] = math.pi**2/30*a.T**4*hb/(rel["v"]**2/2)
    json.dump(out, open("w7_pinned.json", "w"), indent=1, default=float)
