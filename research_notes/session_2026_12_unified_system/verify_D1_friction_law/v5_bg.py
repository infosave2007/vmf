"""V6 background from the C1/C4 engine (cfit, vbg) and its continuation vn.After; saved as arrays. argv: m alpha tag"""
import os, sys, json, math
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "C4_joint_point"))
import numpy as np, jlib
from jlib import vn, vbg
m, al, tag = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
U, I, o, r = jlib.bg(m, al, fit="pd_d1"); rel = vn.release(U, I); a = vn.After(U, I, rel, r["delta"]); q = np.concatenate([np.linspace(rel["p"], rel["p"]+.6, 1500), np.linspace(rel["p"]+.6, a.pe, 4500)[1:]])
Y = np.array([a.sol.sol(p) for p in q]); L = np.array([U.lnF(p, r["delta"]) for p in q]); N = jlib.Noise(U, I, r["delta"], r["N1"])
np.savez(os.path.join(os.environ["UNI_SCRATCH"], "work_verify_d_law", "bg_%s.npz" % tag), p=q, lv=Y[:, 0], h=Y[:, 1], n=Y[:, 2]-a.n, lF=L[:, 0], lFp=L[:, 1], H0=a.H0, W=N.W, m0=N.m0, k2=N.k2, kpiv=a.pivot()/a.H0, hb=a.hb, m=m, al=al, T=N.T, N1=r["N1"], P=U.P, eN=rel["n"]-I["N0"], h_=I["h"], vac=N.total(al, "closed")["vacuum"])
print(tag, U.P, r["C"], N.W, N.m0, N.k2, "vacuum spread, C4 engine:", N.total(al, "closed")["vacuum"], "lnF", L[0, 0], "efolds", rel["n"]-I["N0"])
