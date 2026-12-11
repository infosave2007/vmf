"""Independent NS check: own apparent-EOS map (derived from sqrt|q| q^mn = sqrt|g|(g^mn - k T^mn)), own TOV+Hinderer
integrator for the static branch; then (separately) the producer's star_block/likelihood_block on MY map object for the
rotation-corrected primary statistic.  Host EOS tables are built with the repository code (same as the producer)."""
import sys, json, math, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
sys.path.insert(0, "/home/user/vmf/verification")
import nvg_heldout_joint_likelihood_audit as JL
import nvg_forward_band_propagation_audit as FB
HBARC = 197.3269804
RHOC = 1.4292e11/HBARC**3            # MeV/fm^3
KC = 1.602176634e32*6.67430e-11/299792458.0**4*1e6   # MeV/fm^3 -> km^-2
MSUN = 1.32712440018e20/299792458.0**2/1e3           # km

def own_map(e, P, s, rc=RHOC):
    k = s/rc
    A = 1 + k*e; B = 1 - k*P
    U = B**1.5/np.sqrt(A); b = np.sqrt(A*B)      # -q00/-g00, qii/gii (orthonormal g frame)
    # Einstein tensor of q from R^mu_nu(q) = (delta - q^{mu a} g_{a nu})/kappa:  q^00 g_00 = 1/U, q^ii g_ii = 1/b
    rq = (1 + 0.5/U - 1.5/b)/k
    pq = (-1 + 0.5/U + 0.5/b)/k
    return rq, pq

class MyApparent:
    def __init__(self, phys, s, rc=RHOC, n=60000):
        self.phys, self.s, self.rc = phys, s, rc
        P = np.logspace(-12, math.log10(phys.p_max), n); P[-1] = phys.p_max
        e = np.array([phys.eps_dedp(float(p))[0] for p in P])
        # use series-safe evaluation at small k e via mpmath-free expm1 trick: compute with float128 where possible
        import mpmath as mp
        mp.mp.dps = 60
        rows = []
        for ee, pp in zip(e, P):
            k = mp.mpf(s)/mp.mpf(rc); A = 1 + k*mp.mpf(ee); B = 1 - k*mp.mpf(pp)
            U = B**mp.mpf(1.5)/mp.sqrt(A); b = mp.sqrt(A*B)
            rows.append((float((1 + 0.5/U - 1.5/b)/k), float((-1 + 0.5/U + 0.5/b)/k)))
        rq = np.array([r[0] for r in rows]); pq = np.array([r[1] for r in rows])
        ok = (P > 1e-9) | True
        assert np.all(np.diff(pq) > 0), "pq not monotone"
        self.P, self.e, self.pq, self.rq = P, e, pq, rq
        good = pq > 0
        self.lpq = np.log(pq[good]); self.lrq = PchipInterpolator(self.lpq, np.log(rq[good]))
        self.lP = PchipInterpolator(self.lpq, np.log(P[good]))
        self.p_max = float(pq[-1]); self.pmin = float(pq[good][0]); self.jumps = []
        self.cq2 = np.diff(pq)/np.diff(rq); self.pq_hi = pq[1:]
    def eps_dedp(self, pq):
        if pq <= 0: return 0.0, 1.0
        if pq < self.pmin: return self.phys.eps_dedp(pq)
        l = math.log(pq); lr = float(self.lrq(l)); d = float(self.lrq(l, 1))
        r = math.exp(lr); return r, d*r/pq
    def P_phys(self, pq): return math.exp(float(self.lP(math.log(pq))))
    def n_of_P(self, pq): return self.phys.n_of_P(self.P_phys(pq))
    def max_cs2_below(self, pq): return self.phys.max_cs2_below(self.P_phys(pq))

def tov(eos, Pc, Psurf=1e-9):
    def rhs(r, y):
        m, p, yy = y
        if p <= Psurf: return [0, 0, 0]
        e, dedp = eos.eps_dedp(p)
        ek, pk = e*KC, p*KC
        el = 1/(1 - 2*m/r)
        dnu = 2*el*(m + 4*np.pi*r**3*pk)/r**2
        dm = 4*np.pi*r**2*ek
        dp = -(ek + pk)*dnu/2/KC
        Q = 4*np.pi*el*(5*ek + 9*pk + (ek + pk)*dedp) - 6*el/r**2 - dnu**2
        dy = -yy**2/r - yy*el*(1 + 4*np.pi*r**2*(pk - ek))/r - r*Q
        return [dm, dp, dy]
    ev = lambda r, y: y[1] - Psurf*1.0000001
    ev.terminal = True; ev.direction = -1
    r0 = 1e-5; ec = eos.eps_dedp(Pc)[0]*KC
    sol = solve_ivp(rhs, [r0, 40], [4/3*np.pi*r0**3*ec, Pc, 2.0], events=ev, rtol=1e-10, atol=1e-14, method="DOP853", max_step=0.02)
    R = sol.t_events[0][0]; m, p, yR = sol.y_events[0][0]
    C = m/R
    k2 = (8*C**5/5)*(1 - 2*C)**2*(2 + 2*C*(yR - 1) - yR)/(2*C*(6 - 3*yR + 3*C*(5*yR - 8)) + 4*C**3*(13 - 11*yR + C*(3*yR - 2) + 2*C**2*(1 + yR)) + 3*(1 - 2*C)**2*(2 - yR + 2*C*(yR - 1))*math.log(1 - 2*C))
    return m/MSUN, R, 2*k2/(3*C**5)

def branch(eos):
    lP = np.linspace(math.log(3.0), math.log(eos.p_max*0.97), 46)
    M = np.array([tov(eos, math.exp(x))[0] for x in lP])
    i = int(np.argmax(M))
    f = lambda x: -tov(eos, math.exp(x))[0]
    res = minimize_scalar(f, bounds=(lP[max(i-1, 0)], lP[min(i+1, len(lP)-1)]), method="bounded", options={"xatol": 1e-5})
    xmax = res.x; Mmax = -res.fun; Rmax = tov(eos, math.exp(xmax))[1]
    out = {"M_max": Mmax, "R_at_Mmax": Rmax, "Pc_Mmax": math.exp(xmax)}
    for Mt in (1.34, 1.36, 1.4, 1.418, 1.44, 2.0, 2.07):
        if Mt > Mmax: out[f"R{Mt}"] = None; continue
        j = np.searchsorted(M[:i+1], Mt)
        x = brentq(lambda x: tov(eos, math.exp(x))[0] - Mt, lP[max(j-1, 0)], min(lP[j], xmax) if j <= i else xmax, xtol=1e-10)
        m, R, L = tov(eos, math.exp(x)); out[f"R{Mt}"] = R; out[f"L{Mt}"] = L
    return out

def static_stats(br, nuc):
    p = {"1_Mmax_J0740": br["M_max"], "2_R207_J0740": br["R2.07"] if br["R2.07"] is not None else br["R_at_Mmax"],
         "3_R134_J0030": br["R1.34"], "4_R1418_J0437": br["R1.418"], "5_R144_J0614": br["R1.44"],
         "6_Lt_GW170817": FB.lambda_tilde(1.36, 1.36, br["L1.36"], br["L1.36"]), "7_S2_0p10": nuc["S2_0p10"], "8_EPNM_0p10": nuc["EPNM_0p10"]}
    s = JL.fixed_model_stats(p, JL.TERMS, np.random.default_rng(7), ndraw=20000)
    return {"chi2": s["chi2"], "p": s["p_chi2_nu"], "z_PIT": s["z_PIT"], "max_abs_z": s["max_abs_z_PIT"], "pred": {JL.SHORT[k]: v for k, v in p.items()}}

def main():
    sys.path.insert(0, "/home/user/vmf/research_notes/session_2026_12_new_sector/E_eibi")
    import e2_neutron_stars as E2     # used ONLY for the host table builders (repository calls)
    out = {}
    for name in sys.argv[1:]:
        tab, nuc = E2.tw99_inputs() if name == "TW99" else E2.bridge8_inputs(31.0, 60.0)
        eos, info = FB.build_eos(tab, crust="sly", match="eps", pressure="consistent")
        res = {"nuc": nuc}
        for lab, s in (("GR", 0), ("EiBI_neg", -1), ("EiBI_pos", +1)):
            t0 = time.time()
            use = eos if s == 0 else MyApparent(eos, s)
            br = branch(use)
            r = {"own_static": br, "own_static_stats": static_stats(br, nuc)}
            if s == -1:
                # producer engine on my map (rotation corrected primary statistic)
                stars = JL.star_block(use, rotation=True)
                lik = JL.likelihood_block(stars, nuc, ndraw=20000)
                pr = lik["primary_rotation"]
                r["engine_on_my_map"] = {"M_max": stars["M_max"], "R_of_M": stars["R_of_M"], "chi2": pr["chi2"], "p": pr["p_chi2_nu"],
                                         "z_PIT": pr["z_PIT"], "max_abs_z": pr["max_abs_z_PIT"], "passes_S": pr["passes_S"], "flags": pr["flags"],
                                         "pred": pr["predictions"], "static_chi2": lik["secondary_static"]["chi2"]}
                # centre density ratio
                Pc = br["Pc_Mmax"]; Pphys = use.P_phys(Pc); r["x_centre"] = eos.eps_dedp(Pphys)[0]/RHOC
                r["min_cq2"] = float(use.cq2[use.pq_hi <= Pc].min()); r["max_cq2"] = float(use.cq2[use.pq_hi <= Pc].max())
            r["wall"] = time.time() - t0
            res[lab] = r
            print(name, lab, json.dumps({k: (v if k != "R_of_M" else None) for k, v in r.items()}, default=float)[:1500], flush=True)
        out[name] = res
    json.dump(out, open(__file__.replace(".py", f"_{'_'.join(sys.argv[1:])}.json"), "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
