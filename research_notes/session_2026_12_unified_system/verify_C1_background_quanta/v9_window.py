"""Width of the P window: P moved off the fit by d (the freeze point misses its target by 0.591 d); effect on the distances of the late history; charge window as d ln R0."""
from joint import *
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def late(st, P, off):
    x0 = vbg.X0(st["h"], EB); R, M = 4.18e-5/st["h"]**2*x0, st["omega_m"]*x0; H0 = math.sqrt(x0*(1-x0)/3); n = np.linspace(-4, 0, 401); z0 = FRZ*P/40+off
    def run(lv, full=False):
        U = Uni(P=P, cde=st["c_de"], d0=st["delta0"], xs=st["x_s_over_x0"]*x0, VDE=x0*math.exp(lv)); h = lambda n, y: U.H((y[1]*math.exp(-3*n))**2/2+U.V(y[0])[0]+R*math.exp(-4*n)+M*math.exp(-3*n))
        s = solve_ivp(lambda n, y: [y[1]*math.exp(-3*n)/h(n, y), -math.exp(3*n)*U.V(y[0])[1]/h(n, y)], (-9, 0), [z0, 0.], rtol=1e-9, atol=1e-13, dense_output=True, method="LSODA"); return np.array([h(a, s.sol(a)) for a in n])/H0 if full else h(0, s.y[:, -1])/H0-1
    c = math.log((1-st["omega_m"]+2*st["delta0"]*st["x_s_over_x0"])/Uni(P=P, cde=st["c_de"], VDE=1.).V(z0)[0]); return n, run(brentq(run, c-1.2, c+1.2, xtol=1e-9), True)
D = lambda h, n: np.append(np.cumsum((((np.exp(-n)/h)[1:]+(np.exp(-n)/h)[:-1])/2*.01)[::-1])[::-1], 0)
out = {}
for f in ("pd_d1", "pd_dovekie_d1", "pd_pantheonplus_d03"):
    n, a = late(FITS[f], 48., 0.)
    for d in (.01, .1, .3): _, b = late(FITS[f], 48., -.591*d); r = D(b, n)[:-9]/D(a, n)[:-9]-1; out[f"{f}:dP={d}"] = {"shift_of_freeze_point": -.591*d, "max_rel_distance_z>0.1": float(np.max(abs(r))), "dlnR0_equivalent": .591*d/1.2247}; print(f, d, out[f"{f}:dP={d}"], flush=True)
json.dump(out, open("v9_window.json", "w"), indent=1)
