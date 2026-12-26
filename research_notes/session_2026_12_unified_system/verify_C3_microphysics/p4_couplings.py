"""What the decay coupling does besides the decay.
a) one-loop potential from the fermion at chi_0; b) thermal rate of the Higgs portal from the one-loop spectral function with a width; c) force of a constant or ambient source on chi at the end of the plateau; d) neutral fermion lifetime."""
from p0 import *
sys.path.insert(0, os.path.join(ROOT, "verify_H2_one_action_cycle"))
from vmod import tune, fits, dN, Uni, FRZ
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from p1_background import solve
G0 = (5.96/.7)**2*HS; MS = (.05, .2, .5, 1., 2., 5., 20., 200., 2e3, 1.18e4)
def loop(m, al, Nc=1):
    """Gamma=Nc y^2 m/(8 pi); V1=-4 Nc M^4/(64 pi^2)(ln(M^2/m^2)-3/2), M=y chi_0, over m^2 chi_0^2/2"""
    y2 = 8*math.pi*al/Nc; M2 = y2*CH0**2; a = 4*Nc*M2**2/64/math.pi**2/(m*m*CH0**2/2); return a, a*(math.log(M2/m/m)-1.5)
def region():
    out = []
    for m in MS:
        amin = G0/m; ak = Hrad(m/3)/m
        nl = brentq(lambda l: math.log(loop(m, math.exp(l))[0]/.1), -80, 0); wl = brentq(lambda l: loop(m, math.exp(l))[1]-.1 if loop(m, math.exp(l))[1] > 0 else -1, math.log(1e-3*m/CH0), 0)
        r = dict(m_GeV=m, alpha_min=amin, alpha_max_T_lt_m_over_3=ak, loop_over_W_at_that_edge_no_log=loop(m, ak)[0], loop_over_W_at_that_edge_with_log=loop(m, ak)[1], alpha_max_loop_no_log=math.exp(nl), alpha_max_loop_with_log=math.exp(wl))
        r["decades_if_quartic_is_tuned"] = math.log10(min(ak, math.exp(nl))/amin); r["decades_if_not_tuned"] = math.log10(min(ak, math.exp(wl))/amin); out.append(r)
    return out
def higgs_c(w, g, mh=.5):
    """Gamma T/mu^2 for L=-mu sigma |H|^2, four real fields, Breit-Wigner spectral function; w=m/T, g=width/T, mh=thermal mass/T"""
    p = np.linspace(1e-3, 14, 500) if g > .008 else np.linspace(1e-3, 14, 6000); e = np.sqrt(p*p+mh*mh); I = []
    for q, E in zip(p, e):
        x = np.unique(np.concatenate([np.linspace(-20, 20, 1200), E+g*np.sinh(np.linspace(-6, 6, 300)), -E+g*np.sinh(np.linspace(-6, 6, 300)), w-E+g*np.sinh(np.linspace(-6, 6, 300)), w+E+g*np.sinh(np.linspace(-6, 6, 300))])); x = x[(abs(x) < 20) & (abs(x) > 1e-6) & (abs(x-w) > 1e-6*w)]
        A = lambda z: 4*g*z/((z*z-E*E)**2+4*g*g*z*z)
        with np.errstate(over="ignore"): n = lambda z: 1/np.expm1(np.clip(z, -300, 300)); I.append(np.trapezoid(A(x)*A(w-x)*(1+n(x)+n(w-x)), x)/2/math.pi)
    return float(np.trapezoid(p*p/2/math.pi**2*np.array(I), p)*2/2/w)
def portal():
    """integral of the portal rate over H above 130 GeV with T(H) of matter domination with a decaying source: rho_r=(2/5) Gamma rho/H"""
    chk = {str(z): higgs_c(3., z, .05)*3*8*math.pi/(1+2/math.expm1(1.5)) for z in (.03, .015)}; tab = {f"m/T={w:g},width/T={g:g}": higgs_c(w, g) for w in (.003, .03, .3) for g in (.01, .03, .1)}; rows = []
    # scattering counted only while T>m: below that the rate is the vacuum decay with order-one corrections
    for m, Gh in ((2., 3e-8), (20., 4e-4), (300., None), (2e3, None), (1.18e4, None)):
        ak = Hrad(m/3)/m
        for c in (.03, 1., 3.):
            def I(al):
                G = al*m; mu2 = 8*math.pi*G*m if Gh is None else G/Gh*(125.2**2-m*m)**2/246.**2; T = np.geomspace(max(T_at(G), 130., m), 1e4*max(m, 130.), 4000); H = np.array([max(math.pi**2*ge(t)/36*t**4/G/MP**2, Hrad(t)) for t in T]); return float(np.trapezoid(c*mu2/T/H*8/3, np.log(T)))
            v = I(ak); a = ak if v < .1 else math.exp(brentq(lambda l: math.log(I(math.exp(l))/.1), math.log(G0/m), math.log(ak))); rows.append(dict(m_GeV=m, c=c, integral_at_T_dec_m_over_3=v, alpha_max=a, decades=math.log10(a/(G0/m))))
    return dict(vacuum_check_should_be_1=chk, c_table=tab, rows=rows)
def source():
    """J(chi-A)sqrt(F): static shift of chi is J/(sqrt(F) m^2). Direct integration with small m0 checks it, then the real mass is inserted."""
    U, I = solve(fits()["pd_dovekie_d1"], 2e3, 2.7e-21); o = U.cyc(I["phase"], .5, trace=True); L = o["late"]; R, M = o["R"], o["M"]; H0 = I["H0"]; n1 = L.t[-1]; n0 = brentq(lambda n: L.sol(n)[0]-24.6*U.q, I["N0"], n1)
    nh = brentq(lambda n: L.sol(n)[0]-31.2*U.q, I["N0"], n1); lF = U.lnF(31.2*U.q)[0]
    def go(m0, J, end):
        # y=chi-A in e^{lnF/2} units would hide the effect; chi-A itself is integrated, A dropped (linear response)
        def f(n, y):
            p, pi = L.sol(n); a3 = math.exp(3*n); v = pi/a3/U.G(p)[0]; H = U.H(U.G(p)[0]*v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M/a3); l, lp = U.lnF(p); mm = m0*U.mass(p)[0]/U.m
            return [y[1]/H, (-(3*H+lp*v+mm)*y[1]-mm*mm*y[0]-J*math.exp(-l/2))/H]
        return solve_ivp(f, (n0, end), [-J/m0**2*math.exp(-U.lnF(24.6*U.q)[0]/2), 0.], method="LSODA", rtol=1e-7, atol=[1e-12, 1e-12*m0]).y[0, -1]
    t = [dict(m0_over_H0=q, shift_over_static_formula_at_31p2=go(q*H0, H0**2, nh)/(-1./q**2*math.exp(-lF/2)), growth_from_31p2_to_33=go(q*H0, H0**2, n1)/go(q*H0, H0**2, nh)) for q in (30., 100., 300.)]
    e = math.exp(-lF/2); a_end = math.exp(I["N0"]-n1); rows = []
    for m in (2., 20., 200., 2e3, 1.18e4):
        al = 1e2*G0/m; y = math.sqrt(8*math.pi*al); Mp = m/3
        if m < 125: # Gamma_h of the Standard Model for a light Higgs, crude, factor 3
            Gh = {2.: 3e-8, 20.: 4e-4}[m]; mu = math.sqrt(al*m/Gh)*(125.2**2-m*m)/246.
        else: mu = math.sqrt(8*math.pi*al)*m
        Jh = mu*246.22**2/2; Jf = y*4*Mp**3/16/math.pi**2; rho = .313*3*(.6734*2.1332e-42)**2*MP**2; Jm = mu*246*.3*rho*a_end**3/246/125.2**2; tol = .05*CH0
        rows.append(dict(m_GeV=m, alpha=al, mu_GeV=mu, shift_over_chi0_Higgs_vacuum=Jh/m**2*e/CH0, cancellation_needed_Higgs=tol*m*m/e/Jh, shift_over_chi0_scalar_Yukawa_vacuum=Jf/m**2*e/CH0, cancellation_needed_Yukawa=tol*m*m/e/Jf,
                         ambient_matter_shift_over_chi0_full_mass=Jm/m**2*e/CH0, mass_fraction_where_matter_shift_reaches_5pc=math.sqrt(Jm*e/m**2/tol), H_at_release_over_m=float(U.H((L.sol(n1)[1]*math.exp(-3*n1))**2/2+U.V(L.sol(n1)[0])[0])*UNIT/m)))
    return dict(lnF_31p2=lF, linear_tests=t, rows=rows)
def quartic():
    out = {}
    for lab, f in (("none", None), ("minus 10 percent at chi_0", .5/math.sqrt(1.2)), ("minus 30 percent", .5/math.sqrt(3.6))):
        a, b = 41.7, 41.; g = lambda P: (lambda z: z[0].cyc(z[1]["phase"], .5, stopH=1e6*z[1]["H0"])["phi_freeze"]*40/P-FRZ)(tune(fits()["pd_dovekie_d1"], chi0=.5, m=2e3/UNIT, al=2.7e-21, R0=R0C, P=P, C=249., fitm=False, f=f)); fa, fb = g(a), g(b)
        for _ in range(12):
            c = b-fb*(b-a)/(fb-fa); a, fa, b = b, fb, c; fb = g(b)
            if abs(fb) < 1e-8: break
        U, I = tune(fits()["pd_dovekie_d1"], chi0=.5, m=2e3/UNIT, al=2.7e-21, R0=R0C, P=b, C=249., fitm=False, f=f); d = dN(U, I, names=("radiation", "today")); out[lab] = dict(N1=d["N1"], fNL=d["fNL_rad"], R_today=d["R_today"], r_shift=-d["dphi_dzeta"]/2/math.sqrt(6))
    return out
def hnl():
    """Majorana neutral lepton: Gamma ~ 2*c U^2 GF^2 M^5/(192 pi^3), c~10 (crude, from memory, factor 3); must decay faster than chi"""
    GF = 1.166e-5; return [dict(m_chi=m, M=.45*m, U2_needed=G0/(20*GF**2*(.45*m)**5/192/math.pi**3), excluded_mass_below_0p35_to_0p5=bool(.45*m < .35)) for m in (.05, .2, .5, 1., 2., 5., 20.)]
if __name__ == "__main__":
    o = {}
    if len(sys.argv) > 1: o = json.load(open(os.path.join(HERE, "p4_couplings.json")))
    for k, f in ((("region", region), ("portal", portal)) if len(sys.argv) < 2 else ())+( ("source", source), ("quartic", quartic), ("hnl", hnl)):
        o[k] = f(); print(k)
        for r in (o[k] if isinstance(o[k], list) else [o[k]]): print("  ", json.dumps(r, default=float))
        save("p4_couplings.json", o)
