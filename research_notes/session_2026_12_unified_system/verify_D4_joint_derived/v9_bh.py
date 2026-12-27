"""V7 continued. If the growth law of arXiv:2305.01005 is taken as true at all times: share of matter in stars that reach the critical mass, with the condensation time of arXiv:1804.05857, 0.047 (R/v)(R m v)^3/log(R m v), against the allowed share of black holes 3e-21 to 2e-19 (number of block D3). First halos: powers of m from the table of D4. Below: the lowest alpha where the share drops to the limit, against the half-energy edge alpha=5.5e-3 m/M_Pl. The same with the time (R m v/2 pi)^3 used by D3 and D4."""
import json, os, math, numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); D4 = os.path.join(os.path.dirname(HERE), "D4_joint_derived"); MP = 2.435e18
T = [(p["m_GeV"], *(p["generations"][0][k] for k in ("H_over_m", "R_m", "v"))) for p in json.load(open(os.path.join(D4, "g3_heavy.json")))["points"]]; A = np.log(np.array(T)); Q = [np.polyfit(A[:, 0], A[:, i], 1) for i in (1, 2, 3)]; first = lambda m: [math.exp(np.polyval(q, math.log(m))) for q in Q]
G = 1/8/math.pi
def star(m, al, nu, two_pi=False, ti=.1):
    H, R, v = first(m); R, v = R/nu, v*nu**.5; M = R*v*v/G; eps = math.sqrt(.5*M*v*v/(.0542*G*G*M**3)); z = R*v; t = .047*R/v*(z/(2*math.pi) if two_pi else z)**3/math.log(z); tau = 2/3/al/t; f = lambda x: 3*math.log(1+x**3/eps**2)-5*math.log(1-x)-math.log((tau+ti)/(1+ti)); x = brentq(f, 1e-9, .99) if tau > 1.01 else 0.; return x*M*G/.633, x, tau
def share(m, al, two_pi=False):
    f = lambda n: star(m, al, n, two_pi)[0]-1; 
    if f(.3) > 0: return 1.
    if f(30.) < 0: return 0.
    n = brentq(f, .3, 30.); return math.erfc(n/math.sqrt(2))*star(m, al, n, two_pi)[1]
def edge(m, lim, two_pi=False):
    f = lambda q: math.log(max(share(m, 10**q, two_pi), 1e-300)/lim); return 10**brentq(f, -24, -12) if f(-24) > 0 > f(-12) else None
rows = []
for m in (50., 100., 200., 500., 1e3, 2e3, 4e3, 6500.):
    r = dict(m_GeV=m, half_energy_edge=5.5e-3*m/MP); 
    for l in (3e-21, 2e-19): r["alpha_above_which_share_below_%g" % l] = edge(m, l); r["same_with_2pi_%g" % l] = edge(m, l, True)
    r["tau_at_edge"] = star(m, r["half_energy_edge"], 1.)[2]; r["share_at_half_energy_edge"] = share(m, r["half_energy_edge"]); r["share_there_with_2pi"] = share(m, r["half_energy_edge"], True); rows.append(r); print({k: float("%.2g" % v) if v else v for k, v in r.items()})
json.dump(rows, open(os.path.join(HERE, "v9_bh.json"), "w"), indent=0)
