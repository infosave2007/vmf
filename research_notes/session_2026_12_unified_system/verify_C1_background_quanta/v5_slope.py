"""Loss of charge at m=1e-13 and 1e-14: r_shift against the total charge, C fixed; width of the P window; two solvers at a corner; A and B at slow decay; share of quanta at decay."""
from joint import *
sys.path.insert(0, os.path.join(HERE, "..", "H2_one_action_cycle"))
out = {}; st = FITS["pd_dovekie_d1"]; sv = lambda: json.dump(out, open("v5_slope.json", "w"), indent=1, default=float)
for m in (1e-14, 1e-13, 2e-13, 4e-13):
    for x in (.0309, .0515, .1035, .207):
        P, U, I, _ = background(st, m, 1e-20, x*HB, 48.); d = dn(U, I); out[f"r:{m:.0e}:{x}"] = dict(P=P, **d); print(m, x, P, d["r_shift"], flush=True)
sv()
# h2core at a corner
import h2core as h2
J = json.load(open("v2_joint.json"))
for k in ("pd_dovekie_d1:4e-13:6e-23", "pd_dovekie_d1:1e-15:8e-20"):
    r = J[k]; P, U, I, _ = background(st, r["m"], r["alpha"], r["R0_over_hbar"]*HB, r["P"], C=r["C"]); a = U.cyc(I["phase"], .5)
    M = lambda c, s=None: h2.Model(h2.Params(P=U.P, V_DE=U.VDE, c_de=U.cde, x_s=U.xs, delta0=U.d0, chi0=.5, m=U.m, alpha=U.al, B=U.B, C=U.C, R0=U.R0, n_sw=200.)).cycle(I["phase"], c, stop_H=s)
    b = M(.5); H = math.sqrt(I["x0"]*I["orr"]*1e36/3); n = [M(c, H)["N_stop"] for c in (.495, .505)]; f = [M(c)["phi_freeze"] for c in (.495, .505)]
    out["h2core:"+k] = q = dict(phi_freeze=[a["phi_freeze"], b["phi_freeze"]], N_cycle=[a["n_end"], b["N_end"]], phase=[a["phi_end"], b["phase_end"]], r_shift=[r["r_shift"], -(f[1]-f[0])/(n[1]-n[0])/2/math.sqrt(6)]); print(k, q, flush=True)
sv()
# late history with the P of variant C against P=40 at equal parameters (V_DE refitted to H0 for each P, field at rest at FRZ P/40)
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def late(name, P):
    st = FITS[name]; x0 = vbg.X0(st["h"], EB); R, M = 4.18e-5/st["h"]**2*x0, st["omega_m"]*x0; H0 = math.sqrt(x0*(1-x0)/3); n = np.linspace(-4, 0, 401)
    def run(lv, out=False):
        U = Uni(P=P, cde=st["c_de"], d0=st["delta0"], xs=st["x_s_over_x0"]*x0, VDE=x0*math.exp(lv)); V = U.V
        h = lambda n, y: U.H((y[1]*math.exp(-3*n))**2/2+V(y[0])[0]+R*math.exp(-4*n)+M*math.exp(-3*n))
        s = solve_ivp(lambda n, y: [y[1]*math.exp(-3*n)/h(n, y), -math.exp(3*n)*V(y[0])[1]/h(n, y)], (-9, 0), [FRZ*P/40, 0.], rtol=1e-10, atol=1e-14, dense_output=True, method="LSODA"); return np.array([h(a, s.sol(a)) for a in n])/H0 if out else h(0, s.y[:, -1])/H0-1
    c = math.log((1-st["omega_m"]+2*st["delta0"]*st["x_s_over_x0"])/Uni(P=P, cde=st["c_de"], VDE=1.).V(FRZ*P/40)[0]); return n, run(brentq(run, c-1.2, c+1.2, xtol=1e-10), True)
D = lambda h, n: np.append(np.cumsum((((np.exp(-n)/h)[1:]+(np.exp(-n)/h)[:-1])/2*.01)[::-1])[::-1], 0)
for f in ("pd_d1", "pd_dovekie_d1", "pd_pantheonplus_d03"):
    n, a = late(f, 40.)
    for P in (46.7, 49.5): _, b = late(f, P); out[f"late:{f}:{P}"] = q = {"max_rel_H": float(np.max(abs(b/a-1))), "max_rel_distance_z>0.1": float(np.max(abs(D(b, n)[:-9]/D(a, n)[:-9]-1)))}; print(f, P, q, flush=True)
sv()
