"""A1 by another route: ADM action in unitary gauge Psi=Psi(t), Bianchi I with shear, and a symbolic linear test.

S = int N a1a2a3 [ (H1H2+H1H3+H2H3)(-1)/N^2 ... ] : R/2 -> -(H1H2+H2H3+H3H1)/N^2 (after dropping a total derivative),
cuscuton: s*Psidot/N - U(Psi), matter: phidot^2/(2N^2)-V. s=-1 is the V9 sign. Then:
 - is delta0>0 necessary? field variable q with mu^2(q)=dPsi/dq; linear modes through the turnaround at delta0=0;
 - constant-Psi modes contain neither delta0 nor U'': the only singular quantity is the variable Psi itself.
"""
import json, math
import sympy as sp, numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
t = sp.symbols("t"); s = sp.symbols("s"); N, a, b, c, P, f = (sp.Function(n)(t) for n in "NabcPf")
U, V = sp.Function("U"), sp.Function("V"); vol = a * b * c; H = [q.diff(t) / q for q in (a, b, c)]
L = -vol / N * (H[0] * H[1] + H[1] * H[2] + H[2] * H[0]) + vol * (s * P.diff(t) - N * U(P)) + vol * (f.diff(t)**2 / (2 * N) - N * V(f))
def EL(q): return sp.expand((L.diff(q) - L.diff(q.diff(t)).diff(t)).doit())
one = {N: 1}
def g1(e): return sp.simplify(e.subs(N, 1).doit())
rho = f.diff(t)**2 / 2 + V(f); p = f.diff(t)**2 / 2 - V(f); th = sum(H); UP = sp.Subs(U(sp.Symbol("w")).diff(sp.Symbol("w")), sp.Symbol("w"), P)
e2 = H[0] * H[1] + H[1] * H[2] + H[2] * H[0]
out = {"N: H1H2+H2H3+H3H1 - rho - U": str(g1(EL(N) / vol) - sp.simplify(e2 - rho - U(P)) if False else sp.simplify(g1(EL(N) / vol) - (e2 - rho - U(P))))}
eP = g1(EL(P) / vol).doit(); up = sp.Symbol("u1"); eP = eP.replace(lambda k: isinstance(k, (sp.Derivative, sp.Subs)) and k.has(U), lambda k: up)
out["Psi: residual of -s*theta - U'"] = str(sp.simplify(eP - (-s * th - up)))
# trace of the space equations against 2 theta' = -3(rho+p) - 3 s Psidot ... isotropic case
iso = sp.simplify((EL(a) / (b * c)).subs(N, 1).doit().subs({b: a, c: a}).doit()); Hh = a.diff(t) / a
con = sp.simplify(3 * Hh**2 - rho); 
ray = sp.simplify(iso - (0)); expr = sp.simplify(iso.subs(U(P), con)); out["2Hdot + (rho+p) + s Psidot (0 expected up to sign)"] = str(sp.simplify(expr + 0 * ray - (2 * Hh.diff(t) + rho + p + s * P.diff(t)) * sp.Rational(1))) 
# shear: with U'=-s theta the shear decays as 1/a^3 (Einstein), independent of the cuscuton
sh = sp.simplify(((EL(a) * a - EL(b) * b) / vol).subs(N, 1).doit()); out["shear eq minus (1/vol) d/dt[vol(H1-H2)]"] = [str(sp.simplify(sh - k * (vol * (H[0] - H[1])).diff(t) / vol)) for k in (1, -1)]
print(out)
# many cycles: Psi(q) for U(Psi) from pure geometry: 3H^2=x(1-x), x=cos^2 q -> U'=3H fixes dPsi/dq = (dU/dq)/3H
x, xs, d0, q = sp.symbols("x x_s delta0 q", positive=True); X = sp.cos(q)**2
Uq = (-x**2 - 2 * d0 * xs * (1 - sp.exp(-x / xs))).subs(x, X); H3 = sp.sqrt(3) * sp.sin(q) * sp.cos(q)
dP = sp.simplify(Uq.diff(q) / H3); out["dPsi/dq - 4/sqrt3 (x+d0 e^{-x/xs})"] = str(sp.simplify(dP - 4 / sp.sqrt(3) * (X + d0 * sp.exp(-X / xs))))
# linear cuscuton equation in the variable q (regular at delta0=0): dK = (3H)_q dq, compare Psi: dK=U'' dPsi
out["U_PsiPsi at x->0, delta0=0"] = "3H_q/(dPsi/dq) = -sqrt3/(4 x/sqrt3) -> -3/(4x), diverges; in the variable q the coefficient is (3H)_q=sqrt3 cos 2q, finite"
# modes through the turnaround: scalar with V=-V0 const steep-free example; background H from the law with delta0, compare zeta at exit
def cross(D, k, V0=1.0, s_=0.01, z0=1.0, u0=0.0):
    """V=-V0+m f small slope; eqs of the constant-Psi slices: only H(t) enters."""
    m = 0.3
    def rhs(T, y):
        ph, v, Hq, la, z, u = y; X = 6 * Hq * Hq / (1 + math.sqrt(max(1 - 12 * Hq * Hq, 0)))
        Vp = m; e = math.exp(-X / s_); Hd = -.5 * v * v * (1 - 2 * X) / (1 + 2 * D * e)
        K = k * k * math.exp(-2 * la); Y = v * v / 2; S = K + 3 * Y
        return [v, -3 * Hq * v - Vp, Hd, Hq, Hq * (3 * Vp * u - 4 * K * z) / S - v * u / 2, Vp * u / v + 2 * K / (v * S) * ((K - Y) * z - Vp * u)]
    H0 = .2; X = 6 * H0**2 / (1 + math.sqrt(1 - 12 * H0**2)); rho = X + 2 * D * s_ * (1 - math.exp(-X / s_)); v = math.sqrt(2 * (rho + V0))
    ev = lambda T, y: y[2] + H0; ev.terminal = True
    o = solve_ivp(rhs, (0, 60), [0, v, H0, 0, z0, u0], method="DOP853", rtol=1e-10, atol=1e-12, events=ev, dense_output=True)
    g = np.linspace(0, o.t[-1], 4000); Y = o.sol(g); ze = Y[4] - Y[2] * Y[5] / Y[1]; w = Y[1]**2; Xg = 6 * Y[2]**2 / (1 + np.sqrt(np.maximum(1 - 12 * Y[2]**2, 0)))
    return {"delta0": D, "k": k, "zeta_exit": float(ze[-1]), "max_abs_zeta": float(abs(ze).max()), "max_abs_u": float(abs(Y[5]).max()), "min_Psidot": float((2 * w * (Xg + D * np.exp(-Xg / s_)) / (1 + 2 * D * np.exp(-Xg / s_))).min())}
rows = [cross(D, k, z0=z, u0=u) for k in (0.1, 1., 10.) for z, u in ((1, 0), (0, 1)) for D in (1.0, .1, 1e-3, 0.0)]
for r in rows: print(r)
out["modes_through_turnaround"] = rows
# period of U in Psi for V9 numbers, own quadrature
per = []
for D, s_ in ((1., .002), (.3, .002)): per.append([D, s_, 4 * sum(quad(lambda y: 4 / math.sqrt(3) / 4 * (math.cos(y)**2 + D * math.exp(-math.cos(y)**2 / s_)), i * math.pi / 40, (i + 1) * math.pi / 40, epsabs=1e-13)[0] for i in range(40))])
out["period"] = per; print(per)
json.dump(out, open("v1_action.json", "w"), indent=1)
