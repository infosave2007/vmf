"""Explosive production of gauge quanta by chi F Ftilde/(4 Lambda) during the first oscillations of chi.
Linear modes in conformal time: A'' + (k^2 -+ k chi'/Lambda) A = 0. Units: time 1/m, chi in M_Pl, k in m.
Part 1: vacuum (no charged plasma). Part 2: estimate with quench by a conducting plasma."""
from common import *
from multiprocessing import Pool
def background(ratio, chi0=.5, eta_end=60.):
    """radiation + chi; ratio=rho_rad/rho_chi when H=m/200. Start at H=30 m."""
    def run(r0, ev=None):
        def f(e, y):
            a, c, p = y; rho = r0/a**4+p*p/a**2/2+c*c/2; return [a*a*math.sqrt(rho/3), p, -2*a*math.sqrt(rho/3)*p-a*a*c]
        return solve_ivp(f, (0, eta_end), [1., chi0, 0.], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True, events=ev)
    r0 = 3*30.**2; q = lambda e, y: math.sqrt((r0/y[0]**4+y[2]**2/y[0]**2/2+y[1]**2/2)/3)-1/200
    q.terminal = True
    return run(r0, q)                # r0 is fixed by the start: chi_0=0.5 and pure radiation before
def modes(a):
    s, mM = a                          # s=chi0/Lambda
    b = background(0.); S = b.sol; end = b.t[-1]; chi0 = .5
    a_osc = 30**.5; ks = np.geomspace(.02*s, 1.0*s, 40)*a_osc; et = np.linspace(0, end, 1500); rho = np.zeros_like(et)
    for sg in (1, -1):
        E = []
        for k in ks:
            f = lambda e, y: [y[2]*k, y[3]*k, -(k-sg*S(e)[2]*s/chi0)*y[0], -(k-sg*S(e)[2]*s/chi0)*y[1]]
            r = solve_ivp(f, (0, end), [1., 0., 0., 1.], method="LSODA", rtol=1e-7, atol=1e-9, t_eval=et); n = np.full_like(et, np.nan); n[:r.y.shape[1]] = (r.y**2).sum(0)/4-.5; E.append(n)
        E = np.array(E); rho += np.trapezoid(ks[:, None]**4*np.maximum(E, 0)/2/math.pi**2, np.log(ks), axis=0)
    y = S(et); rc = (y[2]/y[0])**2/2+y[1]**2/2; q = rho/y[0]**4/rc*mM**2; i = int(np.nanargmax(q)); return dict(chi0_over_Lambda=s, log10_max_ratio=math.log10(max(q[i], 1e-99)), a_at_max=y[0, i])
def growth(s): r = modes((s, 1.)); return r
if __name__ == "__main__":
    S = [5., 10., 15., 20., 25., 30., 35., 40., 50., 60., 80.]
    with Pool(2) as p: G = p.map(growth, S, chunksize=1)
    for g in G: print(g)
    x = np.array([g["chi0_over_Lambda"] for g in G]); L = np.array([g["log10_max_ratio"] for g in G]); out = {"linear_ratio_for_m_equal_MPl": G, "table": []}
    chiG = .5*MPL; sig = 60.             # sigma=60 T for hypercharge above the weak scale, from memory; varied 20 to 200
    for m in (.05, .2, 2., 20., 200., 2e3, 1.2e4, 6e4):
        row = {"m_GeV": m}
        for thr in (1e-4, .01, 1.):
            y = L+2*math.log10(m/MPL)-math.log10(thr); s = float(np.interp(0, y, x)) if y.max() > 0 else float("nan"); row[f"vac_chi0_over_Lambda_thr{thr:g}"] = s
        s = row["vac_chi0_over_Lambda_thr0.01"]; Lv = chiG/s; row["vac_Lambda_min"] = Lv; row["vac_Gamma_max"] = m**3/64/math.pi/Lv**2; row["vac_ok"] = row["vac_Gamma_max"] > G_LIT
        for sg in (20., 60., 200.):
            # instability per half period stops when (chidot/Lambda)^2/(4 sigma m)=1, T_q=m s^2/(4 sg); energy taken = rho_rad(T_q) below 1 percent of m^2 chi0^2/2
            sq = (.01*m*m*chiG**2/2*30/math.pi**2/106.75)**.125*(4*sg/m)**.5; Lq = chiG/sq; g = m**3/64/math.pi/Lq**2
            row[f"plasma{sg:g}"] = dict(chi0_over_Lambda=sq, Lambda_min=Lq, T_quench=m*sq**2/4/sg, Gamma_max=g, ok=g > G_LIT, T_dec_max=T_of_rate(g))
        out["table"].append(row); print(json.dumps(row, default=float))
    save("c2_preheating.json", out)
