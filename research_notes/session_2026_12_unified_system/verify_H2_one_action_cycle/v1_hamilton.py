"""F1 by the Hamiltonian route. L=-3 a a'^2/N+a^3[phi'^2/2N+F chi'^2/2N-N(V+W)-Psi'-N U]; Psi has a primary constraint p_Psi=-a^3."""
import sympy as s, json
a, N, p, c, Q, pa, pp, pc, lam, Gam, Br, rr, rm = s.symbols("a N phi chi Psi p_a p_phi p_chi lambda Gamma B rho_r rho_m")
V, F, U, W = s.Function("V")(p), s.Function("F")(p), s.Function("U")(Q), s.Function("W")(p, c); pQ = s.Symbol("p_Psi")
H0 = -pa**2/(12*a)+pp**2/(2*a**3)+pc**2/(2*a**3*F)+a**3*(V+W+U)          # N*H0 is the canonical Hamiltonian
q = [(a, pa), (p, pp), (c, pc), (Q, pQ)]
PB = lambda f, g: sum(s.diff(f, x)*s.diff(g, y)-s.diff(f, y)*s.diff(g, x) for x, y in q)
con = pQ+a**3; T = H0+lam*con                                              # gauge N=1, lambda=Psidot
H = PB(a, T)/a; v = PB(p, T); w = PB(c, T); r = {}
z = lambda e: s.simplify(s.expand(e))
rho = v**2/2+V+F*w**2/2+W
r["lapse"] = z(H0/a**3-(rho+U-3*H**2))
r["U_Psi=3H from conservation of the primary constraint"] = z(PB(con, T)/a**3-(3*H-s.diff(U, Q)))
dot = lambda f: PB(f, T)
r["phi"] = z(dot(v)+3*H*v+s.diff(V, p)+s.diff(W, p)-s.diff(F, p)*w**2/2)
r["chi"] = z(dot(F*w)+3*H*F*w+s.diff(W, c))
r["Raychaudhuri modulo the lapse constraint"] = z(2*dot(H)+v**2+F*w**2-lam-(rho+U-3*H**2)*-1) if False else z(2*dot(H)+v**2+F*w**2-lam+(3*H**2-rho-U))
# exchange: any friction F*G*w in the chi equation leaves rho_tot+p balance if fluids take it; W_phi and F' terms cancel between fields
h = F*Gam*w**2; vd = dot(v); wd = (dot(F*w)-s.diff(F, p)*v*w)/F-Gam*w
rd = v*vd+s.diff(V, p)*v+s.diff(F, p)*v*w**2/2+F*w*wd+s.diff(W, p)*v+s.diff(W, c)*w+(-4*H*rr+(1-Br)*h)+(-3*H*rm+Br*h)
r["energy"] = z(rd+3*H*(v**2+F*w**2+4*rr/3+rm))
# law in the variable q, x=cos^2 q: U as a function of x and dPsi/dq from U_Psi=3H
x, d, xs, P = s.symbols("x delta0 x_s P", positive=True); Ux = -x**2-2*d*xs*(1-s.exp(-x/xs)); Hx = s.sqrt(x*(1-x)/3); rx = 3*Hx**2-Ux
r["law"] = z(rx-(x+2*d*xs*(1-s.exp(-x/xs)))); xd = -3*Hx*P/s.diff(rx, x); Psid = s.diff(Ux, x)*xd/(3*Hx); r["law: Raychaudhuri"] = z(2*s.diff(Hx, x)*xd+P-Psid)
print({k: str(e) for k, e in r.items()}); json.dump({k: str(e) for k, e in r.items()}, open("v1_hamilton.json", "w"), indent=1)
