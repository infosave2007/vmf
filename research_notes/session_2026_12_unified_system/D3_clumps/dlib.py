"""Common part of block D3: nine points, background histories from the joint solution (jlib), nothing changed in the functions of the model."""
import os, sys, json, math, pickle
sys.dont_write_bytecode = True; os.environ["OMP_NUM_THREADS"] = "1"
D3 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(D3), "C4_joint_point"))
from jlib import *
from vmod import chi_power
D3 = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(os.environ.get("UNI_SCRATCH", "/tmp"), "work_d_clumps")
UN = 2.2e16**2/MPL; GEVS = 6.582e-25; GEVG = 1.7827e-24                     # GeV per unit of mass; GeV*s; g per GeV
MS = (1e-14, 3.6e-14, 1.3e-13); AH = 2.2e-20
def alphas(m): lo = 4.77e-23/(m*UN); return {"low": lo, "mid": math.sqrt(lo*AH), "high": AH}
PTS = [(m, k, alphas(m)[k]) for m in MS for k in ("low", "mid", "high")]
def hist(m, al, n=4000):
    """history from the bounce to the decay: N, m, H, Omega of phi, radiation, chi; and the solved universe"""
    f = os.path.join(W, "h_%g_%.4g.pkl" % (m, al))
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    U, I, _, r = bg(m, al, full=False); o = U.cyc(I["phase"], .5, trace=True); rows = []
    for S, kind in ((o["field"], 0), (o["fluid"], 1)):
        for x in np.linspace(S.t[0], S.t[-1], n):
            y = S.sol(x); a3 = math.exp(3*x); V = U.V(y[0])[0]
            if kind == 0: F = math.exp(U.lnF(y[0])[0]); mm = U.mass(y[0])[0]; w = y[3]/a3/F; rc = F*(w*w+mm*mm*y[2]**2)/2; v = y[1]/a3; R, Q = y[4], y[5]; c = y[2]
            else: mm = U.m; rc = o["X0"]*math.exp(-y[4])/a3; v = y[1]/a3; R, Q = y[2], y[3]; c = math.sqrt(2*rc)/mm; w = 0.
            K = v*v/2; rr = R*math.exp(-4*x)+Q/a3; rho = K+V+rc+rr; rows.append([x, mm, U.H(rho), K/rho, rr/rho, rc/rho, y[0], c, rho])
    A = np.array(rows); j = np.unique(A[:, 0], return_index=True)[1]; d = dict(A=A[j], r=r, I={k: v for k, v in I.items()}, C=U.C, dl=r["delta"], P=U.P, m=m, al=al)
    nb = o["n_end"]; kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); d.update(kp=kp, Mpc=kp/PIV)   # comoving k of 1/Mpc in units with a=1 at the bounce
    pickle.dump(d, open(f, "wb")); return d
def power(m, al):
    """k^3 P/2pi^2 of delta chi at the bounce, from the pivot to beyond the horizon at m=H"""
    f = os.path.join(W, "p_%g_%.4g.pkl" % (m, al))
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    d = hist(m, al); U, I, _, r = bg(m, al, full=False); o = U.cyc(I["phase"], .5); A = d["A"]; i = np.argmax((A[:, 1] > A[:, 2]) & (A[:, 1] > .9*m)); ko = math.exp(A[i, 0])*A[i, 2]
    k = np.concatenate([np.geomspace(d["kp"], ko/30, 14)[:-1], np.geomspace(ko/30, 1., 26)]); P = np.array([chi_power(U, I, o, q, r["delta"]) for q in k]); out = dict(k=k, P=P, ko=ko, kp=d["kp"]); pickle.dump(out, open(f, "wb")); return out
if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(W, exist_ok=True)
    def one(p):
        d = hist(p[0], p[2]); q = power(p[0], p[2]) if p[1] == "mid" else None; A = d["A"]; i = np.argmax((A[:, 1] > A[:, 2]) & (A[:, 1] > .9*p[0])); e = np.argmax((A[:, 5] > .5)); g = np.where(A[:, 5] > .5)[0][-1]
        return p, d["r"]["P"], d["r"]["R0_over_hbar"], "osc N,H/m,Om", A[i, 0], A[i, 2]/p[0], A[i, 3:6], "dom", A[e, 0], A[e, 2]/p[0], "end", A[g, 0], A[g, 2]/p[0]/p[2], None if q is None else (q["ko"], q["kp"], list(zip(q["k"], q["P"]))[::4])
    with Pool(2) as p:
        for x in p.imap(one, PTS): print(x, flush=True)
