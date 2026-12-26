"""Grid (m, alpha) for the main fit and ten fits on a line of alpha: joint background, noise, five cycles. Usage: j2_grid.py grid|fits"""
from jlib import *
from multiprocessing import Pool
KIN = [z for z in LAWS if z[1] != "smooth"]
def point(a):
    m, al, fit, lab, extra = a; k = dict(m=m, alpha=al, fit=fit, shape=lab)
    try:
        U, I, o, r = bg(m, al, fit, lab, extra=extra); N = Noise(U, I, r["delta"], r["N1"]); c = chain(U, I, 5); lc = late_check(U, I)
        k.update({x: r[x] for x in ("P", "C", "delta", "R0_over_hbar", "N0", "N_cycle", "m_GeV", "T_dec_GeV", "k_l2_next_over_T", "N1", "R_today", "r_shift", "fNL", "S_over_zeta", "dNeff_gravitons_max")})
        k.update(A_s_noise_chain=N.As, T_release_over_H0=N.T, window_H0=N.W, k2_over_T=N.k2/N.T, lnF_release=N.a.l0, cycles=sum(x != "trap" for x in c), trap="trap" in c, phase_change=max(abs(c[i+1][0]-c[i][0]) for i in range(1, len(c)-1)) if len(c) > 2 and "trap" not in c else None,
                 Om_ratio=lc["Omega_m_ratio"], zeq_ratio=lc["z_eq_ratio"], vacuum={q: N.total(al, "closed", q)["vacuum"] for q in ("quintic", "septic", "cubic")}, spread={f"{l}+{q}": N.total(al, l, q)["total"] for l, q in KIN}, alpha_max_item3={f"{l}+{q}": aedge(N, l, q) for l, q in KIN if l != "closed"})
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:150]
    return k
MS = [1e-17, 3e-17, 1e-16, 3e-16, 1e-15, 3e-15, 1e-14, 3e-14, 1e-13, 2e-13, 4e-13, 1e-12, 1e-11]; AL = [1e-6, 1e-10, 1e-14, 1e-16, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22, 1e-23, 1e-24, 1e-25]
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "grid": J = [(m, a, BASE, MAIN, None) for m in MS for a in AL if T_dec(m, a) > 3e-3]
    else: J = [(m, 1e-20 if m > 5e-16 else 3e-21, f, MAIN, None) for m in (1e-16, 1e-15, 1e-14, 1e-13, 3e-13, 1e-12) for f in sorted(FITS)]
    out = []
    with Pool(int(os.environ.get("NP", "1"))) as p:
        for r in p.imap(point, J):
            out.append(slim(r)); s = r.get("spread", {}); print("%.0e %.0e %s" % (r["m"], r["alpha"], r["fit"]), r.get("fail") or "P %.3f C %.1f r %.4f T %.3g vac %.4f lit %.3g sept %.3g m3 %.3g cyc %d amax %s" % (r["P"], r["C"], r["r_shift"], r["T_dec_GeV"], r["vacuum"]["quintic"], s["m+quintic"], s["m+septic"], s["m3+quintic"], r["cycles"], r["alpha_max_item3"]["m+quintic"]), flush=True); save(f"j2_{w}.json", out)
