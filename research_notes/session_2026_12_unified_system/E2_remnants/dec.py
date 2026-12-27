"""Decay of dense clumps and nucleosynthesis limits. Clump: mean density rho in units of rho_0=178 rho_m(first collapse), mass M in units of M1. g=y delta/m, R in 1/m, times in s, energies per entropy in GeV."""
import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D4 = os.path.join(HERE, "..", "D4_joint_derived"); MP = 2.435e18; GEVS = 6.582e-25; UN = 2.2e16**2/MP; BETA = math.sqrt(.75)
S = json.load(open(os.path.join(HERE, "s1_spectrum.json"))); _l = lambda f: np.polyfit([math.log(p["m_GeV"]) for p in S], [math.log(f(p)) for p in S], 2)
FIT = [_l(f) for f in (lambda p: p["H_first_over_m"], lambda p: p["R1_m"], lambda p: p["v1"], lambda p: p["generations"][0]["M_g"])]
def first(m): """H/m, R m, v of the first halos; quadratic in ln m through the three computed points"""; x = math.log(m); return [math.exp(np.polyval(q, x)) for q in FIT[:3]]
def g1(m, al): """y delta/m in a halo of 178 mean densities at the first collapse, rho=m^2 delta^2/2"""; H = first(m)[0]; return math.sqrt(8*math.pi*al/BETA)*math.sqrt(2*178*3)*H*MP/m
def T_rh(m, al):
    G = al*m; g = 10.75
    for _ in range(40): T = (90/math.pi**2/g)**.25*math.sqrt(G*MP/3)*1.; g = np.interp(math.log(T), np.log([1e-4, 5e-4, 2e-3, .02, .1, .15, .2, .5, 1, 5, 100, 1e3]), [3.36, 5., 10.6, 10.8, 17.2, 25, 50, 65, 75, 86, 90, 106.75])          # Gamma = 3H at decay
    return T
def clump(m, al, rho, M): H, R1, v1 = first(m); R = R1*(M/rho)**(1/3); v = v1*M**(1/3)*rho**(1/6); return g1(m, al)*math.sqrt(rho), R, v
def ratio(g, R, v, kind):
    """decay rate over Gamma. slow: 1/(1+X); fast: every outgoing state filled once; central: law measured in D3 with the broad part"""
    X = g*R*np.minimum(1., g/v)
    if kind == "slow": return 1/(1+X)
    if kind == "fast": return np.minimum(np.maximum(1., np.sqrt(g)), 4/(4+X)+np.where(g > 1, 11*g*g/R, 0.))
    return np.minimum(np.maximum(1., np.sqrt(g)), 1/(1+X)+np.where(g > .3, .32*g*(1+np.log(1+R/np.sqrt(np.maximum(g, 1.))))/R, 0.))
_l0 = np.linspace(0, 14, 900); _M = np.exp(-_l0)
def left(m, al, rho, M, kind, T):
    """share of the clump mass that is left at the time T (s); the clump expands while it loses mass, r~1/M"""
    g, R, v = clump(m, al, rho, M); e = ratio(g*_M**2, R/_M, v*_M, kind); t = GEVS/(al*m)*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(_l0))]); return np.interp(np.log(T), np.log(t+1e-300), _M, right=0.)
def left_star(m, al, lam, T):
    """star of chi (Schroedinger-Poisson ground state, D3 d3_halos): g=2 y lam^2 M_Pl/m, R=1.83/lam; slow rate: 1/(1+gR) plus half of the broad part measured by D3; r~1/M holds for the star too"""
    g, R = math.sqrt(8*math.pi*al/BETA)*2*lam**2*MP/m, 1.83/lam; gg, RR = g*_M**2, R/_M; e = np.minimum(np.maximum(1., np.sqrt(gg)), 1/(1+gg*RR)+np.where(gg > .3, .16*gg*(1+np.log(1+RR/np.sqrt(np.maximum(gg, 1.))))/RR, 0.)); t = GEVS/(al*m)*np.concatenate([[0], np.cumsum((1/e[1:]+1/e[:-1])/2*np.diff(_l0))]); return np.interp(np.log(T), np.log(t+1e-300), _M, right=0.)
def t_relax(m, rho, M):
    """formation time of a star by wave relaxation, 0.047 (R/v)(R m v)^3/ln(R m v), arXiv:1804.05857, in s"""
    _, R, v = clump(m, 1e-20, rho, M); q = R*v; return .047*R/v*q**3/max(math.log(q), 1.)/m*GEVS
# ---- limits on m Y (GeV per entropy) released around t
TG = np.array([.1, .3, 1., 3., 10., 30., 100., 300., 1e3, 3e3, 1e4, 1e5, 1e6]); LT = np.array([.1, .3, 1., 3., 10., 50., 100., 1e3, 1e4, 1e5, 1e6, 1e12])
LEP = np.array([1., 1e-4, 1e-6, 7e-7, 5e-7, 1e-6, 1e-6, 4e-9, 1e-9, 5e-11, 5e-12, 1e-13]); HAD = np.array([1e-6, 5e-9, 3e-10, 1e-10, 6e-11, 4e-11, 4e-12, 2e-14, 3e-15, 6e-15, 1e-14, 1.2e-14])          # read by eye in verify_D3 from figures 12, 13 of arXiv:1709.01211 (30 GeV)
lg = lambda t, a, b: np.exp(np.interp(np.log(t), np.log(a), np.log(b))); T_of_t = lambda t: 1e-3*np.where(t < 3, .86, 1.32)/np.sqrt(t)
def L_any(t):
    """every product. Before 1 s: remnants must not carry more energy than the radiation; after 1 s: 5 percent; after 1e4 s electromagnetic cascades, half of the energy electromagnetic"""
    t = np.asarray(t, float); w = np.where(t < 1, 1., .05)*.75*T_of_t(t); return np.where(t >= 1e4, np.minimum(w, 2*lg(t, LT, LEP)), w)
_p = json.load(open(os.path.join(D4, "g1_clumps.json")))["pion_limit_full"]; PT, PN = np.array(_p["t"]), np.array(_p["n"])*8.7e-11
def L_pion(t, m, npi):
    """npi charged pions per N, two N per quantum of energy m"""
    return np.minimum(L_any(t), lg(t, PT, PN)*m/(2*npi))
L_had = lambda t: np.minimum(lg(t, LT, HAD), L_any(t))
