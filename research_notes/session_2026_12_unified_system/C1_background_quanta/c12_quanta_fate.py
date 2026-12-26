"""Chi quanta with their whole spectrum through freeze, chi domination and decay at joint points: free streaming, E=sqrt(m^2+k^2/a^2), decay rate alpha m^2/E (m follows phi)."""
from cfit import *
if __name__ == "__main__":
    M = json.load(open(HERE/"c6_map.json")); d = json.load(open(HERE/"c2_quanta_shapes.json")); k0 = 10.**np.array(d["log10k"]); n0 = 10.**np.array(d["shapes"][MAIN]["log10n_C249"]); out = {}
    n0 = np.where(k0**4*n0 < 1e-9, 0, n0)
    for key in ("1e-15:1e-20", "1e-14:1e-20", "1e-13:1e-18", "1e-13:1e-24", "1e-17:1e-06"):
        r = M[key]; U, I, _, _ = solve(FITS["pd_dovekie_d1"], r["m"], r["alpha"], SHAPES[MAIN], R0=r["R0_over_hbar"]*HB(2.2e16), C=r["C"], P=r["P"], tune_only=True, n_outer=3)
        o = U.cyc(I["phase"], .5, stopH=1e4*I["H0"], trace=True); F, G, W = o["field"], o["fluid"], o["late"]; rows = []
        for S, a, b, kind in ((F, F.t[0], F.t[-1], 0), (G, G.t[0], G.t[-1], 1), (W, W.t[0], W.t[-1], 2)):
            for n in np.linspace(a, b, 3001):
                y = S.sol(n); a3 = math.exp(3*n)
                if kind == 0: c = U.eqs(0., y[0], 0., y[2], 0.); w = y[3]/a3/c[1]; rc = c[1]*w*w/2+c[0]-U.V(y[0])[0]; v = y[1]/a3; R, Q = y[4], y[5]
                elif kind == 1: rc = o["X0"]*math.exp(-y[4])/a3; v = y[1]/a3; R, Q = y[2], y[3]
                else: rc = 0.; v = y[1]/a3; R, Q = o["R"], o["M"]
                rho = v*v/2+U.V(y[0])[0]+rc+R*math.exp(-4*n)+Q/a3; rows.append([n, U.mass(y[0])[0], rho, U.H(rho), rc])
        A = np.array(rows); N, m, rho, H, rc = A.T; hb = HB(2.2e16); res = {}
        # k below the table: k^3 n constant (entry during kination), down to aH at freeze of the comoving horizon at m=H
        i = np.argmax(m > H); kosc = math.exp(N[i])*H[i]; ke = np.exp(np.arange(math.log(kosc), math.log(k0[0]), .115)); k = np.concatenate([ke, k0]); nk = np.concatenate([n0[0]*(k0[0]/ke)**3, n0])
        E = np.sqrt(m[:, None]**2+(k*np.exp(-N)[:, None])**2); g = U.al*m[:, None]**2/E/H[:, None]; dn = np.diff(N, prepend=N[0])[:, None]; tau = np.cumsum(g*dn, axis=0)
        w = hb*k**3*nk/2/math.pi**2*math.log(k0[1]/k0[0]); rq = np.exp(-3*N)*np.sum(w*E*np.exp(-tau), axis=1); f = rq/rho; idec = np.argmax(tau[:, 0] > 1); T = lambda j: (30*rho[j]/math.pi**2/10.75)**.25*2.2e16/1
        sel = N > N[idec]; alive = np.where(f > 1e-15)[0][-1]
        out[key] = res = {"share_at_decay": float(f[idec]), "share_max_after_freeze_and_chi_domination": float(np.max(np.where(rc > .5*rho, f, 0))), "share_later_max": float(f[sel].max()), "energy_scale_GeV_when_share_below_1e-15": float((rho[alive]*30/math.pi**2/10.75)**.25*2.2e16), "S_bound_3_times_share": float(3*f[sel].max()), "share_from_k_below_table": float((np.exp(-3*N[idec])*np.sum((w*E[idec]*np.exp(-tau[idec]))[:len(ke)]))/rho[idec])}
        print(key, res, flush=True)
    json.dump(out, open(HERE/"c12_quanta_fate.json", "w"), indent=1)
