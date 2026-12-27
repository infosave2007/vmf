"""Kinetic model against own 3D runs: closed boxes M=20 (L=18), M=50 (L=36) and isolated Gaussian clouds M=12, M=20 with an absorbing layer. Law: arXiv:2305.01005 (8) with tau_i=-0.1, x_e=0. 'slow' = factor by which the kinetic time must be stretched to give the 3D star mass."""
import os, sys, json, math; sys.dont_write_bytecode = True
import k1_kinetic as k; from k1_kinetic import *
from scipy.optimize import brentq
W = os.environ["E3_WORK"]; out = []
law = lambda tau, e: brentq(lambda x: 3*math.log(1+x**3/e**2)-5*math.log(1-x)-math.log((tau+.1)/1.1), 1e-12, .999) if tau > 1 else 0.
def series(f): d = np.load(os.path.join(W, f+".npz")); return d["T"], MU3*(4*math.pi*d["X"])**.25, d["S"], d["e0"], json.loads(str(d["meta"]))
MU3 = 2.0618
def med(T, m, t, w=.12): q = (T > t*(1-w)) & (T < t*(1+w)); return float(np.median(m[q])) if q.any() else None
for name, M, L in (("box_M20_L18_n64_s1", 20, 18), ("box_M50_L36_n96_s1", 50, 36)):
    T, m, S, e0, me = series(name); eps = math.sqrt(.75/GAM)/M; tg = me["tgr"]; R = (3/4/math.pi)**(1/3)*L; r = np.geomspace(1e-3*R, R, 200); h = Halo(r, None, .1*eps*M, 0., box=(M, 1.)); H = h.run(40*tg, eps=.02); base = med(T, m, .4*tg, .3); fo = [next((float(t) for t in np.arange(.5, 3, .02) if (med(T, m, t*tg) or 0) > z*base), None) for z in (1.15, 1.35)]; rows = []
    for tau in (1.5, 2, 2.2, 3, 4, 6, 8, 10, 12.5):
        if tau*tg*1.1 > T[-1]: break
        a = med(T, m, tau*tg); b = float(np.interp(tau*tg, H[:, 0], H[:, 1])); ts = float(np.exp(np.interp(a, H[:, 1], np.log(H[:, 0])))); rows.append(dict(tau=tau, star_3d=a, law=law(tau, eps)*M, kinetic=b, slow=tau*tg/ts))
    out.append(dict(run=name, eps=eps, tgr=tg, formation_over_tgr=fo, x3_over_eps2_last=float((rows[-1]["star_3d"]/M)**3/eps**2), rows=rows)); print(name, "eps %.3f formation at %s tgr (peak 15 and 35 percent above noise)" % (eps, fo)); [print("   ", {a: round(b, 3) for a, b in q.items()}) for q in rows]
for name in ("halo_M12_L24_n96_s1", "halo_M20_L50_n160_s1"):
    if not os.path.exists(os.path.join(W, name+".npz")): continue
    T, m, S, e0, me = series(name); M, L, sr = me["M"], me["L"], me["sr"]; r = np.geomspace(2e-3*sr, .85*L/2, 220); rho = np.exp(-r*r/2/sr**2)+1e-14; rho *= M/(4*math.pi*np.sum(weights(r)*rho)); h = Halo(r, rho, .5, 0.); H = h.run(T[-1]*3, eps=.03); E0 = e0[1]+e0[2]-1.4186*M*M/L; rows = []; n = len(S)
    for t in np.geomspace(max(T[-1]/12, 10), T[-1]*.9, 7):
        a = med(T, m, t); b = float(np.interp(t, H[:, 0], H[:, 1])); i = np.argmin(abs(S[:, 0]-t)) if n else None; mt = float(np.interp(t, S[:, 0], S[:, 1])); E = float(np.interp(t, S[:, 0], S[:, 2]+S[:, 3]-1.4186*S[:, 1]**2/L)); ts = float(np.exp(np.interp(a, H[:, 1], np.log(H[:, 0])))); rows.append(dict(t=t, star_3d=a, star_energy_over_E0=GAM*a**3/abs(E0), mass_left=mt, energy_left=E, kinetic=b, slow=t/ts))
    out.append(dict(run=name, E0=E0, E0_kinetic=h.E0, rows=rows)); print(name, "E0", E0, "kinetic E0", h.E0); [print("   ", {a: round(b, 3) for a, b in q.items()}) for q in rows]
json.dump(out, open("k3_compare.json", "w"), indent=0, default=float)
