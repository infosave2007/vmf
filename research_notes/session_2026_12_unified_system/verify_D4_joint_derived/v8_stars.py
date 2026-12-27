"""V7. Own numbers for item (10): half-energy edge in alpha for a halo of 178 mean densities formed at H=Gamma; star mass by law (8) of arXiv:2305.01005 (tau_i=-0.1, x_e=0) with halo numbers from own check of block D3 (v3_growth.json) and from the table of D4; range of times where the law was tested by its authors."""
import json, os, math
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); MP = 2.435e18
def X(m, al, b, h=1.): g2 = 8*math.pi*al/b*2*178*3*(h*al*MP/m)**2; Rv = 1/(h*al*math.sqrt(178/2)); return g2*Rv          # g^2 R/v in units of m
def t_half(x): return x*.5/math.log(2)                                    # dM/dt=-M/(1+X0 M): t_half=ln2+X0/2
edge = {}
for m in (1.98768, 25.84):
    for b in (.6, .87): edge["m=%g beta=%g" % (m, b)] = brentq(lambda q: t_half(X(m, 10**q, b))-.1, -26, -12); edge["m=%g beta=%g" % (m, b)] = 10**edge["m=%g beta=%g" % (m, b)]
def star(H1, Rm, v, mG, al):
    """core-halo point eps=v_star/v_halo mass share: eps^2=E/(gamma M^3), gamma=0.0542 G^2 m^2, E=M v^2/2*..."""
    G = 1/(8*math.pi); M = 8*math.pi*Rm*v*v; g = .0542*G*G; E = .5*M*v*v; eps = math.sqrt(E/(g*M**3)); mvR = v*Rm; b = .7                    # units m=1, M_Pl=1 (reduced); t_gr=b sqrt2/(12 pi^3) m v^6/(G^2 rho^2 L)
    rho = 3*M/(4*math.pi*Rm**3); L = math.log(mvR); tgr = b*math.sqrt(2)/(12*math.pi**3)*v**6/(G*G*rho*rho*L); tau = (2/3/al)/tgr if al else 0; f = lambda x: 3*math.log(1+x**3/eps**2)-5*math.log(1-x)-math.log((tau+.1)/1.1); x = brentq(f, 1e-9, .99); Mc = .633/G
    return dict(eps=eps, tau=tau, share=x, over_critical=x*M/Mc, tested_to=20)
o = dict(half_energy_edge_alpha=edge, stars=[]); T = json.load(open(os.path.join(ROOT, "D4_joint_derived", "g3_heavy.json")))["points"]; K = json.load(open(os.path.join(ROOT, "D4_joint_derived", "k1_costs.json")))["stars"]
near = lambda mG: min(T, key=lambda p: abs(math.log(p["m_GeV"]/mG)))["generations"][0]
for s in K: g = near(s["m_GeV"]); r = star(g["H_over_m"], g["R_m"], g["v"], s["m_GeV"], s["alpha"]/1.); r.update(m_GeV=s["m_GeV"], alpha=s["alpha"], builder=s["typical"]); o["stars"].append(r); print(r)
for p in json.load(open(os.path.join(ROOT, "verify_D3_clumps", "v3_growth.json"))): r = star(0, p["mR"], p["v"], p["m_GeV"], dict(high=2.2e-20, low=1.846e-24, mid=3.83e-22)[p["label"]]); print("halo of the checker of D3", p["m_GeV"], r); o["stars"].append(dict(halo="checker of D3", m_GeV=p["m_GeV"], **r))
from math import erfc
for s in K:                                                  # rare halos of the same mass: R/nu, v nu^0.5; nu where the star is critical at H=Gamma
    g = near(s["m_GeV"]); f = lambda n: star(0, g["R_m"]/n, g["v"]*n**.5, s["m_GeV"], s["alpha"])["over_critical"]-1; n = brentq(f, .2, 40) if f(.2) < 0 < f(40) else None; o.setdefault("rare", []).append(dict(m_GeV=s["m_GeV"], alpha=s["alpha"], nu=n, mass_share=n and erfc(n/math.sqrt(2)), builder_nu=s["nu_critical"], builder_share=s["mass_share_of_such_halos"])); print(o["rare"][-1])
o["relaxation_time_over_builder"] = [(lambda g: dict(m_GeV=p["m_GeV"], builder=g["relax_time_over_t"], published_0p047_R_over_v_times_Rmv_cubed=.047*g["R_m"]/g["v"]*(g["R_m"]*g["v"])**3/math.log(g["R_m"]*g["v"])*1.5*g["H_over_m"]))(p["generations"][0]) for p in T]; [print(x) for x in o["relaxation_time_over_builder"]]
print(edge); json.dump(o, open(os.path.join(HERE, "v8_stars.json"), "w"), indent=0)
