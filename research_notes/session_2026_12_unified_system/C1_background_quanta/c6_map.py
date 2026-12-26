"""Map over (m, alpha) for variant C: joint solution of P, B, V_DE, C, delta for the main shape and the main fit."""
from cfit import *
from multiprocessing import Pool
MS = [10.**-j for j in range(18, 9, -1)]; ALS = [10.**-j for j in range(6, 25, 2)]
def job(a):
    m, al, lab, fit, chi0, full = a; k = f"{m:.0e}:{al:.0e}"
    T = T_dec(m, al)
    if T < 5e-3: return k, {"m": m, "alpha": al, "T_dec_GeV": T, "skip": "T_dec<5 MeV"}
    try:
        U, I, o, r = solve(FITS[fit], m, al, SHAPES[lab], q_of_C(lab), Spec(SHAPES[lab]["edge"]), chi0=chi0, full=full, C={.1: 5000., .3: 700., 1.: 90.}.get(chi0, 249.)); r.update(matter_efolds(U, I, o, r) if full else {}); return k, r
    except Exception as e: return k, {"m": m, "alpha": al, "T_dec_GeV": T, "fail": type(e).__name__+" "+str(e)[:100]}
def matter_efolds(U, I, o, r):
    """e-folds during which chi dominates (rho_chi>half), quanta: when nonrelativistic, share of the energy at decay, Gamma T/(m H) where T=m"""
    o = U.cyc(I["phase"], U.chi0, stopH=1e4*I["H0"], trace=True); F, G = o["field"], o["fluid"]; hb = HB(I["Eb"])
    N1, N2 = G.t[0], G.t[-1]; N = np.linspace(N1, N2, 4001); z = G.sol(N); X = o["X0"]*np.exp(-z[4]-3*N); H = np.array([U.H((p*math.exp(-3*n))**2/2+U.V(f)[0]+x+M*math.exp(-3*n)+R*math.exp(-4*n)) for n, x, f, p, R, M in zip(N, X, *z[:4])])
    rho = 3*H*H; dom = X/rho > .5; g = U.al*U.m; Ndec = float(np.interp(1., z[4], N))
    # field branch, where chi may dominate already
    Nf = np.linspace(F.t[0], N1, 1500); yf = F.sol(Nf); ff = []; mf = []
    for n, y in zip(Nf, yf.T):
        a3 = math.exp(3*n); W, FF, _, mm, _, _ = U.eqs(0., y[0], 0., y[2], 0.); w = y[3]/a3/FF; v = y[1]/a3; rc = FF*w*w/2+FF*mm*mm*U.u(y[2])[0]; ff.append(rc/(v*v/2+U.V(y[0])[0]+rc+y[4]*math.exp(-4*n)+y[5]/a3)); mf.append(mm)
    dN_dom = float(np.sum(dom)*(N[1]-N[0])+np.sum(np.array(ff) > .5)*(Nf[1]-Nf[0]))
    # quanta: spectrum of the table shape at this C, comoving k (a=1 at the bounce), free streaming, decay with time dilation
    k = 10.**np.arange(-1.5, 1.01, .1); n0 = r["_n"](k) if "_n" in r else None
    q0 = r["R0_over_hbar"]*hb-2*Q1T*hb; kk = .8                 # one representative comoving momentum, peak of k^4 n
    E = np.sqrt(U.m**2+(kk*np.exp(-N))**2); tau = np.concatenate([[0], np.cumsum(np.diff(N)*(g*U.m/E/H)[1:])]); rq = q0*np.exp(-3*N)*E/kk*np.exp(-tau); fr = rq/rho
    return {"efolds_chi_dominated": dN_dom, "N_decay": Ndec, "N_quanta_nonrel": math.log(kk/U.m), "quanta_share_at_decay": float(np.interp(Ndec, N, fr)), "quanta_share_max_after_domination": float(np.max(np.where(dom, fr, 0))) if dom.any() else None,
            "quanta_unDecayed_at_chi_gone": float(np.exp(-tau[-1])), "graviton_share_at_decay": float(2*Q1T*hb*math.exp(-4*Ndec)/np.interp(Ndec, N, rho))}
if __name__ == "__main__":
    out = {}; J = [(m, a, MAIN, "pd_dovekie_d1", .5, True) for m in MS for a in ALS]
    with Pool(2) as p:
        for k, r in p.imap(job, J):
            out[k] = r
            if "P" in r: print(k, "P %.3f C %.1f d %.5f N0 %.2f Nc %.2f T %.3g T/m %.2g k/T %.3g R %.4f rs %.4f fNL %.3f S %.2e dom %.1f q@dec %.1e un %.1e" % tuple(r[x] for x in ("P", "C", "delta", "N0", "N_cycle", "T_dec_GeV", "T_dec_over_m", "k_l2_next_over_T", "R_today", "r_shift", "fNL", "S_over_zeta", "efolds_chi_dominated", "quanta_share_at_decay", "quanta_unDecayed_at_chi_gone")), flush=True)
            elif "fail" in r: print(k, r, flush=True)
            json.dump(out, open(HERE/"c6_map.json", "w"), indent=0, default=float)
