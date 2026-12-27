"""First clumps, halos and stars for heavy points that block D3 did not compute; its linear code is used, with the charge of the phi quanta added to the background. argv: m:alpha,..."""
import os, sys, json, math
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "D3_clumps"))
import dlib, jlib
dlib.W = os.path.join(os.environ["UNI_SCRATCH"], "work_d_joint", "clumps"); os.makedirs(dlib.W, exist_ok=True); _q = jlib.q_of_C
jlib.q_of_C = lambda lab: (lambda f: (lambda C: f(C)+1.22))(_q(lab))
import d1_linear, d3_halos
from multiprocessing import Pool
def job(p): m, al = p; lab = "a%.3g" % al; d1_linear.run((m, lab, al)); return d3_halos.point(m, lab, al)
if __name__ == "__main__":
    P = [tuple(map(float, x.split(":"))) for x in sys.argv[2].split(",")]
    with Pool(2) as p: O = []; 
    out = []
    with Pool(2) as p:
        for o in p.imap(job, P): out.append(o); json.dump(dict(points=out), open(os.path.join(HERE, "g3_%s.json" % sys.argv[1]), "w"), indent=0, default=float); g = o["generations"][0]; print(o["m_GeV"], o["alpha"], o["dom_efolds"], o["efolds_dom_to_first_clumps"], {k: float("%.3g" % v) for k, v in g.items() if k in ("H_over_m", "R_m", "v", "y_delta_over_m", "M_g", "sol_share", "sol_M_over_crit", "relax_time_over_t")}, flush=True)
