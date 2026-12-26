"""M2: does chi follow eps*phi up to the release, with the mass switched off by the code's own ramp? chi integrated in full, no adiabatic assumption. m0 far below the real 1e45 H0; trend with m0 and Gamma is reported."""
from c5_chi0 import *
def run():
    vbg.Uni = Mix; r = [x for x in json.load(open(os.path.join(HERE, "c5_chi0.json")))["M2"] if x["m_GeV"] == 2e3][0]; Mix.eps = r["eps"]
    U, I = tune(ST, chi0=r["chi_start"], m=2e3/UNIT, al=r["alpha"], R0=R0C, P=r["P"], C=CC, fitm=False); vbg.Uni = Uni
    o = U.cyc(I["phase"], r["chi_start"], trace=True); L, T, Cn = o["late"].sol, o["turn"], o["contr"]; R, M = o["R"], o["M"]; H0 = I["H0"]; n1 = o["late"].t[-1]
    n0 = brentq(lambda n: L(n)[0]-25.5*U.q, I["N0"]-1, n1); a_, d_ = release(U, o); full = a_+d_; out = {"adiabatic_prediction_chi_at_next_bounce": full, "eps_phi_off": a_, "runs": []}
    # F varies by e^-254: use y=chi, u=chidot with friction 3H+lnF' v
    def step(m0, y0, al):
        def f(n, y):
            p, pi = L(n); a3 = math.exp(3*n); G, _ = U.G(p); v = pi/a3/G; H = U.H(G*v*v/2+U.V(p)[0]+R*math.exp(-4*n)+M/a3); l, lp = U.lnF(p); mm = U.mass(p)[0]/U.m*m0
            return [y[1]/H, (-(3*H+lp*v)*y[1]-al*mm*(y[1]-U.eps*v)-mm*mm*(y[0]-U.eps*p))/H]
        s = solve_ivp(f, (n0, n1), y0, method="DOP853", rtol=1e-9, atol=[1e-11, 1e-11*m0]); c, w = s.y[:, -1]
        # after the mass is off: a^3 F chidot conserved through turnaround and contraction
        p, pi = L(n1); G = 1+math.exp(U.lnF(p)[0])*U.eps**2; v = pi*math.exp(-3*n1)/G; return c, w, c+w/(U.eps*v)*d_
    p0, pi0 = L(n0); v0 = pi0*math.exp(-3*n0)/U.G(p0)[0]
    for q in (100., 200., 400.):
        for al in ((0., .1) if q == 100. else (.1,)):
            for lab, dy in (("in the minimum", 0.), ("shifted by 0.01", .01)):
                if dy and al == 0: continue
                c, w, e = step(q*H0, [U.eps*p0+dy, U.eps*v0], al); out["runs"].append(dict(m0_over_H0=q, Gamma_over_m=al, start=lab, chi_next_bounce=e, error_over_chi0=(e-full)/.5)); print(out["runs"][-1], flush=True)
    return out
if __name__ == "__main__": r = run(); print(r["adiabatic_prediction_chi_at_next_bounce"], r["eps_phi_off"]); save("c5b_tracking.json", r)
