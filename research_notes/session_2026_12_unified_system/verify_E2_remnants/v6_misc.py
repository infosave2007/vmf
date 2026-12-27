"""(a) exact energy per entropy after an exponential decay against .75 T at Gamma=3H; (b) lower edge in alpha of the harmless part at fixed m with the clump masses of the E2 simulation tables, and the rectangle that is left."""
from v3_decay import *
from scipy.integrate import solve_ivp
r = solve_ivp(lambda t, y: [y[0]*math.sqrt((math.exp(-t)*y[0]**-3+y[1]*y[0]**-4)/3), math.exp(-t)*y[0]], (1e-3, 60), [(1.5*1e-3/math.sqrt(3))**(2/3), 1e-9], rtol=1e-9, atol=1e-14); R = r.y[1, -1]          # Gamma=1, rho_m a^3=1, R=rho_r a^4
# sudden: rho=3 (1/3)^2=1/3 at decay, rho_r a^4=rho^(-1/3); energy per entropy ~ 1/R^(3/4)
o = dict(exact_over_sudden_energy_per_entropy=float((R/(1/3)**(-1/3))**-.75)); print(o)
rd = lambda f, t="": [(math.exp(b["ln_rho"]), b["M"], b["share"], t+b["group"]) for b in json.load(open(os.path.join(HERE, "..", "E2_remnants", f)))["bins"]]; B = [b for b in rd("s2_shares.json")+rd("s2_shares_big.json", "big ") if b[2] > 1e-3]
def aedge(m, f):
    lo, hi = max(1e-26, 4.77e-24/m), 1.9e-20*m/2*10; g = np.geomspace(lo, hi, 40); q = [f(m, a) > 1 for a in g]
    if not any(q): return None
    i = max(j for j in range(40) if q[j]); a, b = g[i], g[min(i+1, 39)]
    for _ in range(8): c = math.sqrt(a*b); a, b = (c, b) if f(m, c) > 1 else (a, c)
    return math.sqrt(a*b)
hs = lambda m, a: ex_low(m, a, B, kind="had", law="slow", div=1.)[0]; ty = lambda m, a: ex_high(m, a); rows = []
for m in (100, 127, 160, 200, 260, 330, 420, 600, 1000, 2000, 4000): a1, a2 = aedge(m, ty), aedge(m, hs); top = 1.9e-20*m/2; rows.append(dict(m=m, typical_mass=a1, simulated_masses=a2, top=top, decades_alpha=None if a2 is None else math.log10(top/a2), decades_m=math.log10(6600/m))); print(rows[-1], flush=True)
o["alpha_edge"] = rows; json.dump(o, open("v6_misc.json", "w"), indent=0, default=float)
