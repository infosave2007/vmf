"""Width by the E.B matrix element; reheating temperature conventions with the decay integrated; Planck-suppressed and dimension-5 numbers."""
from p0 import *
import sympy as sp
from scipy.integrate import solve_ivp
def width():
    """L=(chi/Lambda) E.B, since F Ftilde=-4 E.B. For two photons back to back E.B=E1.B2+E2.B1, |E|=|B|=w, sum over linear polarisations, no epsilon tensor"""
    m, L = sp.symbols("m L", positive=True); w = m/2; x, y = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]); n = sp.Matrix([0, 0, 1]); s = 0
    for a in (x, y):
        for b in (x, y): s += (w*a.dot((-n).cross(b)*w)+w*b.dot(n.cross(a)*w))**2/L**2
    # dGamma=1/(2m) |M|^2/(8 pi) (massless two-body), 1/2 for identical photons
    G = sp.simplify(s/(2*m)/(8*sp.pi)/2); return str(G), str(sp.simplify(G/(m**3/(64*sp.pi*L**2))))
def neutrino_like(G):
    """rho_chi+rho_r integrated: T when rho_chi=rho_r and T when rho_chi/rho_r=1e-2, for a rate G"""
    f = lambda N, y: [-3*y[0]-G/H(y)*y[0], -4*y[1]+G/H(y)*y[0]]; H = lambda y: math.sqrt((y[0]+y[1])/3)/MP
    s = solve_ivp(f, (0, 25), [3*(1e4*G*MP)**2, 1e-6*3*(1e4*G*MP)**2], method="LSODA", rtol=1e-9, atol=1e-80, dense_output=True); N = np.linspace(0, 25, 20001); y = s.sol(N); q = np.log(y[0]/y[1])
    T = lambda r: (30*r/math.pi**2/10.75)**.25; g = lambda z: float(np.interp(-math.log(z), -q[2000:], T(y[1][2000:])))
    return dict(T_MeV_at_equality=1e3*g(1.), T_MeV_at_1percent=1e3*g(.01))
if __name__ == "__main__":
    G = (5.96/.7)**2*HS; H1 = Hrad(1e-3); exact = 3*Hrad(5.96e-3)
    o = dict(width=width(), Gamma_min=G, Gamma_min_exact_3H=exact, H_at_1MeV_per_s=H1/HS, T_MeV_Gamma_eq_H=1e3*T_at(G), T_MeV_Gamma_eq_3H=1e3*T_at(G/3), BRIEF_5MeV_in_paper_convention=1e3*T_at(Hrad(5e-3)/3), lifetime_s=HS/G, integrated=neutrino_like(G))
    o["alpha_max_T_lt_m"] = {str(m): Hrad(m)/m for m in (.05, 2., 20., 200., 2e3, 1.2e4)}; o["T_dec_alpha_1e-6"] = {str(m): T_at(1e-6*m) for m in (.05, 200.)}
    o["gravity_mmin_TeV"] = {"c=1": (G*MP**2)**(1/3)/1e3, "c=1/64pi": (64*math.pi*G*MP**2)**(1/3)/1e3}
    o["scalar_photon_decades_short_Lambda=chi0"] = {str(m): math.log10(G*64*math.pi*CH0**2/m**3) for m in (.05, 2., 200., 1.2e4)}
    o["quark_dim5_decades_short"] = {str(m): math.log10(G/(3*(174/CH0)**2*m/8/math.pi)) for m in (.05, 2., 200., 1.2e4)}
    r = 2.52e-47; o["loop"] = {str(m): dict(ratio=m**4/64/math.pi**2/r, slope=r/(4*m**4/64/math.pi**2)) for m in (.002, 2., 2e3)}
    print(json.dumps(o, indent=1)); save("p2_width_bbn.json", o)
