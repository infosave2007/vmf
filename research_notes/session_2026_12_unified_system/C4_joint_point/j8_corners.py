"""All seven items for ten fits at centre and corners. CLASS run directly with the own shift and the own occupation. Usage: j8_corners.py name m,alpha m,alpha ..."""
from jclass import *
from multiprocessing import Pool
def job(a):
    m, al, f = a; k = dict(m=m, alpha=al, fit=f)
    try:
        U, I, o, r = bg(m, al, f); N = Noise(U, I, r["delta"], r["N1"]); c = chain(U, I, 5); lc = late_check(U, I); L5, L10, up = strip(m)
        k.update({x: r[x] for x in ("P", "C", "delta", "R0_over_hbar", "m_GeV", "T_dec_GeV", "r_shift", "fNL", "S_over_zeta", "R_today", "dNeff_gravitons_max")}, phi_today_over_q=U.cyc(I["phase"], U.chi0, stopH=I["H0"]).get("phi_stop", float("nan"))/U.q,
          cycles=sum(x != "trap" for x in c), phase_change=max(abs(c[i+1][0]-c[i][0]) for i in range(1, len(c)-1)) if "trap" not in c else None, Om_ratio=lc["Omega_m_ratio"], zeq_ratio=lc["z_eq_ratio"], k2_over_T=N.k2/N.T, As_noise=N.As,
          penalty=penalties(f, r["r_shift"], N, al), alpha_5MeV=L5, alpha_strict=L10, alpha_T_eq_m=up, spread={f"{l}+{q}": N.total(al, l, q)["total"] for l, q in (("m", "quintic"), ("m", "septic"), ("m3", "quintic"), ("m3", "septic"), ("closed", "quintic"), ("closed", "septic"), ("fermi", "septic"))})
        s = k["spread"]; k["items"] = {"1": k["cycles"] == 5 and k["phase_change"] < 1e-5 and abs(k["Om_ratio"]-1) < 1e-3 and abs(k["zeq_ratio"]-1) < 1e-3, "2": k["penalty"]["total"] < 2, "3": {x: v < .05 for x, v in s.items()}, "4": L5 < al < up, "4strict": L10 < al < up, "5": abs(k["fNL"]+.9) < 10.2 and abs(k["S_over_zeta"]) < .01, "6": k["dNeff_gravitons_max"] < .17, "7": k["cycles"] == 5}
    except Exception as e: k["fail"] = type(e).__name__+" "+str(e)[:150]
    return k
if __name__ == "__main__":
    nm = sys.argv[1]; J = [(*map(float, x.split(",")), f) for x in sys.argv[2:] for f in sorted(FITS)]; out = []
    with Pool(int(os.environ.get("NP", "1"))) as p:
        for r in p.imap(job, J): out.append(slim(r)); print(json.dumps(slim(r)), flush=True); save(f"j8_{nm}.json", out)
