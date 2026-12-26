"""A3 and the modulated mode of A6: own linear system through a whole cycle, separate-universe check, turnaround growth."""
import json, warnings
import numpy as np
from vb import *
from scipy.optimize import brentq
warnings.filterwarnings("ignore")
c = Cyc(); fb, h = settle(c); out = {"phi_bounce": float(fb), "dN": float(h[-1][1]), "phase_spread": float(h[-1][0] - h[-2][0])}
bg = c.run(fb); y, b = find(c, bg, lambda b: math.log(b["x"] / XT)); N0 = float(b["N"]); k0 = SQ(XT / 3) * math.exp(N0)
out["N_today"], out["k0"] = N0, k0
rows = []
def probe(c, o, k, src=0.0, N0=N0):
    r = {}
    for lab, fn, i in (("N30", lambda b: b["N"] - 30, 1), ("today", lambda b: b["N"] - N0, 1)):
        yy, b = find(c, o, fn, i); r["zeta_" + lab] = float(c.zeta(b, yy[6:13])[0])
        if lab == "N30": r["u_N30"] = float(yy[7])
    seg, s = o[2]; ys = s.y[:, -1]; b = c.state(ys, seg); r["zeta_after_turnaround"] = float(c.zeta(b, ys[6:13])[0])
    seg, s = o[-1]; ys = s.y[:, -1]; r["zeta_next_bounce"] = float(ys[6])
    mx = 0; cons = 0
    for seg, s in o:
        for q in s.y.T:
            b = c.state(q, seg); mx = max(mx, abs(c.zeta(b, q[6:13])[1])); K = k * k * math.exp(-2 * b["N"])
            _, C, al, qq, dr = c.pdot(b, q[6:13], k, src); cons = max(cons, abs(C) / (abs(2 * K * q[6]) + b["P"] * abs(q[6]) + abs(dr)))
    r["max_zeta_scalar_slices"], r["max_constraint"] = float(mx), float(cons); return r
for m in (1e-3, 0.1, 1.0, 10.0, 100.0):
    for kap in ((3.0,) if m != 1 else (3.0, 1.5)):
        o = c.run(fb, k=m * k0, kap=kap); r = {"k_over_k0": m, "kappa": kap, **probe(c, o, m * k0)}; rows.append(r); print(r, flush=True)
out["adiabatic"] = rows
rows = []
for m in (1e-3, 1.0):
    o = c.run(fb, k=m * k0, Z0=(0.0, 0.0), src=1.0); r = {"k_over_k0": m, **probe(c, o, m * k0, 1.0)}; rows.append(r); print("mod", r, flush=True)
out["modulated_per_dlncr"] = rows
# separate universe: N at fixed density for two couplings
def Nat(lr, rho): 
    cc = Cyc(lr=lr, lm=.75 * lr); o = cc.run(fb); yy, b = find(cc, o, lambda b: math.log(b["rho"] / rho)); return b["N"], yy[0]
rt = b0 = find(c, bg, lambda b: b["N"] - N0)[1]["rho"]
su = {}
for lab, rho in (("radiation_1e-70", 1e-70), ("today", rt)):
    v = [Nat(s, rho)[0] for s in (-.02, .02)]; su[lab] = float((v[1] - v[0]) / .04)
v = [Nat(s, rt)[0] for s in (-.1, .1)]; su["today_step0.1"] = float((v[1] - v[0]) / .2)
ph = [Nat(s, 1e-70)[1] for s in (-.02, .02)]; su["dphi_freeze"] = float((ph[1] - ph[0]) / .04)
out["separate_universe_dN_dlncr"] = su; print(su)
# turnaround growth: scalar only entry at x=10 xs, random phase rms over the two canonical data
seg, s = bg[1]
yy, b = find(c, bg, lambda b: (b["x"] / c.xs - 10) if b["f"] > 24 else 1.0)
Hin = b["H"]; tr = []
for kk in (0.1, 0.5, 0.9, 1.0, 2.0, 10.0, 100.0, 1000.0):
    K = (kk * Hin)**2; k = kk * Hin * math.exp(b["N"]); v, H = b["v"], b["H"]; S = K + 3 * b["Y"]
    # canonical pair: zeta and 2 a^3 Q zetadot with [u,z]~v/(2a^3 S). WKB oscillator in u: use u = v/ sqrt(K..). two data sets (cos, sin)
    # canonical momentum of u at fixed H: p_u=-2a^3 S z/v (from the symplectic form); omega=k/a
    om = SQ(K); vals = []
    from scipy.integrate import solve_ivp
    amp = {}
    def lin(H_, b_, Z): return Z[0] - b_["H"] * Z[1] / b_["v"]
    def path(u, z):
        Pi = 0; p = (2 * K * z - b["V1"] * u) / v
        q0 = list(yy[:6]); q0[5] = 1.0; q0 += [z, u, p / v, 0, 0, 0, 0]; zs = []; 
        def f(_, q):
            try: bb = c.state(q, ("H", 0, Hin))
            except Exception: return [math.nan] * 13
            d = c.bgdot(bb, Hin) + c.pdot(bb, q[6:13], k, 0.0)[0]; return [a / bb["E"] for a in d]
        ev = lambda _, q: q[5] + 12; ev.terminal = True
        return solve_ivp(f, (0, 400), q0, method="DOP853", rtol=1e-8, atol=[1e-11] * 6 + [1e-12 * max(abs(z), abs(u))] * 7, events=ev, dense_output=True)
    pu = v / (2 * S)                              # z per unit p_u/a^3
    dat = [(1 / SQ(2 * om), 0.0), (0.0, -SQ(om / 2) * pu)]
    so = [path(*d) for d in dat]; T = min(q.t[-1] for q in so); n = 6001 if kk > 50 else 2001; ts = np.linspace(0, T, n)
    P2 = np.zeros(n); G = []
    Hh = None
    for q in so:
        yq = q.sol(ts); Hh = yq[5]; vv = np.exp(yq[1]); P2 += (yq[6] - yq[5] * Hin * yq[7] / vv)**2
    r = np.sqrt(P2 / P2[0]); i = int(r.argmax()); tr.append({"k_over_Hin": kk, "exit": float(r[-1]), "max": float(r[i]), "H_at_max": float(Hh[i])}); print(tr[-1], flush=True)
out["turnaround"] = tr
json.dump(out, open("v3_cycle.json", "w"), indent=1)
