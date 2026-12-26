"""Added after the map (not in declared.json): five cycles inside the passing region. All ten fits at (1e-13,1e-20) and (1e-15,1e-20), the main fit at every passing point."""
import c7_chain
from c7_chain import *
if __name__ == "__main__":
    ps = [tuple(map(float, k.split(":"))) for k in json.load(open(HERE/"c11_penalty.json"))["pass"]]; J = [(n, *p) for p in ((1e-13, 1e-20), (1e-15, 1e-20)) for n in FITS]+[("pd_dovekie_d1", *p) for p in ps if p not in ((1e-13, 1e-20), (1e-15, 1e-20))]; out = {}
    with Pool(2) as p:
        for a, r in p.imap(job, J):
            out["%s:%.0e:%.0e" % a] = r; print(a, r.get("fail") or "cyc %d max phase change %.1e k/T %.4g r %.5f om %.1e zeq %.1e" % (r["cycles"], max(r["phase_change"]), r["k_l2_next_over_T"], r["r_shift"], r["late"]["Omega_m_ratio"]-1, r["late"]["z_eq_ratio"]-1), flush=True); json.dump(out, open(HERE/"c17_pass_chain.json", "w"), indent=0, default=float)
