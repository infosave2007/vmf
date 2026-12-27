"""Second engine for the scatter with phi quanta and relic-neutrino mass: background from the C1/C4 solver (cfit, vbg), mode equation from verify_D1_friction_law/v6c_neutrino_noise.py (text executed with its output directory replaced; the file itself is not changed)."""
import os, sys, json, math, subprocess
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); SC = os.path.join(os.environ["UNI_SCRATCH"], "work_d_joint", "second"); os.makedirs(os.path.join(SC, "work_verify_d_law"), exist_ok=True)
def background(m, al, fit, tag):
    sys.path.insert(0, os.path.join(ROOT, "C4_joint_point")); import numpy as np, jlib
    from jlib import vn
    q = jlib.q_of_C; jlib.q_of_C = lambda lab: (lambda f: (lambda C: f(C)+1.22))(q(lab)); U, I, o, r = jlib.bg(m, al, fit=fit); jlib.q_of_C = q; rel = vn.release(U, I); a = vn.After(U, I, rel, r["delta"]); q = np.concatenate([np.linspace(rel["p"], rel["p"]+.6, 1500), np.linspace(rel["p"]+.6, a.pe, 4500)[1:]])
    Y = np.array([a.sol.sol(p) for p in q]); L = np.array([U.lnF(p, r["delta"]) for p in q]); N = jlib.Noise(U, I, r["delta"], r["N1"]); vac = N.total(al, "closed")["vacuum"]
    np.savez(os.path.join(SC, "work_verify_d_law", "bg_%s.npz" % tag), p=q, lv=Y[:, 0], h=Y[:, 1], n=Y[:, 2]-a.n, lF=L[:, 0], lFp=L[:, 1], H0=a.H0, W=N.W, m0=N.m0, k2=N.k2, hb=a.hb, kpiv=a.pivot()/a.H0); return dict(m=m, alpha=al, fit=fit, P=float(U.P), C=float(r["C"]), r_shift=float(r["r_shift"]), fNL=float(r["fNL"]), S=float(r["S_over_zeta"]), vacuum_C4_engine=float(vac), efolds=float(rel["n"]-I["N0"]))
def job(a):
    m, al, fit, mus = a; tag = "%g_%g_%s" % (m, al, fit); d = background(m, al, fit, tag); src = open(os.path.join(ROOT, "verify_D1_friction_law", "v6c_neutrino_noise.py")).read().replace("os.path.dirname(os.path.abspath(__file__))", repr(SC)); f = os.path.join(SC, "run_v6c.py"); open(f, "w").write(src)
    subprocess.run([sys.executable, f, tag, mus], env={**os.environ, "UNI_SCRATCH": SC}, check=True, stdout=subprocess.DEVNULL); d["rows"] = json.load(open(os.path.join(SC, "v6c_neutrino_noise_%s.json" % tag))); return d
if __name__ == "__main__":
    from multiprocessing import Pool
    J = [(1e-14, 2.5e-23, "pd_pantheonplus_d1", "0,0.1,1.0"), (1e-11, 1.7e-20, "pd_pantheonplus_d1", "0,0.3,1.0"), (3e-13, 6.5e-22, "pd_pantheonplus_d1", "0,0.3,1.0"), (1e-11, 2.5e-23, "pd_d1", "0,0.3")]; out = []
    with Pool(2) as p:
        for d in p.imap(job, J): out.append(d); json.dump(out, open(os.path.join(HERE, "e2_second.json"), "w"), indent=0); print(d, flush=True)
