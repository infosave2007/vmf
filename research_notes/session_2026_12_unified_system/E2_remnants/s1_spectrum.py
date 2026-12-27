"""Linear spectra at three points with the phi quanta (charge 1.22) in the background, code of block D3 (d1_linear). Output: power per ln k at the first collapse and shape history. argv: none"""
import os, sys, json, math
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "D3_clumps"))
import dlib, jlib
dlib.W = os.path.join(os.environ["UNI_SCRATCH"], "work_e_rem", "lin"); os.makedirs(dlib.W, exist_ok=True); _q = jlib.q_of_C
jlib.q_of_C = lambda lab: (lambda f: (lambda C: f(C)+1.22))(_q(lab))
import d1_linear, d3_halos, numpy as np
from multiprocessing import Pool
P = [(1e-14, 7.2e-22), (3e-13, 6.5e-22), (1e-11, 6.5e-22)]
def job(p):
    m, al = p; lab = "a%.3g" % al; o = d1_linear.run((m, lab, al)); h = d3_halos.point(m, lab, al); return o, h
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for o, h in p.imap(job, P):
            g = h["generations"]; j = int(np.argmin(abs(o["N"]-g[0]["N"]))); rows = {}
            for d in (-4, -3, -2, -1, 0, 1, 2, 4): i = int(np.argmin(abs(o["N"]-g[0]["N"]-d))); rows[str(d)] = [float("%.5g" % x) for x in abs(o["D"][:, i])*math.exp(-(o["N"][i]-g[0]["N"]))]
            out.append(dict(m_GeV=h["m_GeV"], m=o["m"], alpha=o["alpha"], ko=o["ko"], k_over_ko=[float("%.6g" % x) for x in o["k"]/o["ko"]], rms_per_lnk_scaled_to_first_collapse=rows, N_first=g[0]["N"], H_first_over_m=g[0]["H_over_m"], dom_efolds=h["dom_efolds"], first=h["efolds_dom_to_first_clumps"], to_decay=h["efolds_first_clumps_to_decay"], M1_g=g[0]["M_g"], R1_m=g[0]["R_m"], v1=g[0]["v"], y_delta_over_m_1=g[0]["y_delta_over_m"], aH_first_over_ko=math.exp(g[0]["N"])*g[0]["H_over_m"]*o["m"]/o["ko"], generations=[{k: g_[k] for k in ("efold", "H_over_m", "M_g", "R_m", "v", "y_delta_over_m")} for g_ in g]))
            print({k: v for k, v in out[-1].items() if k not in ("k_over_ko", "rms_per_lnk_scaled_to_first_collapse", "generations")}, flush=True); json.dump(out, open(os.path.join(HERE, "s1_spectrum.json"), "w"), default=float)
