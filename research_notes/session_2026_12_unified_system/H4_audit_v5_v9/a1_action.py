"""A1. Covariant check of the cuscuton action -mu^2 sqrt(2X)-U(Psi) in an inhomogeneous metric.

ds^2=-N^2 dt^2+A^2 dx^2+B^2(dy^2+dz^2), all functions of (t,x). mu^2 is absorbed in Psi.
1. T_{mu nu} from the definition P_X dPsi dPsi+g P; nabla T = -(EOM) dPsi identically.
2. The reduced action sqrt(-g)(R/2+P) varied in N,A,B gives G=T for the diagonal components.
3. FLRW limit, sign control, U for the law, period and regularity of U(Psi).
"""
import json, math
import numpy as np
import sympy as sp
from scipy.special import ive
from scipy.integrate import quad, solve_ivp

t, x, y, z, e = sp.symbols("t x y z epsilon", real=True)
sg = sp.symbols("sigma")           # sigma=-1: the action of V9; +1: the control
C = (t, x, y, z)
N, A, B, Psi = (sp.Function(n, positive=True)(t, x) for n in ("N", "A", "B", "Psi"))
U = sp.Function("U")
g = sp.diag(-N**2, A**2, B**2, B**2)
gi = g.inv()
root = N * A * B**2

def christoffel():
    return [[[sum(gi[l, s] * (g[s, m].diff(C[n]) + g[s, n].diff(C[m]) - g[m, n].diff(C[s])) for s in range(4)) / 2
              for n in range(4)] for m in range(4)] for l in range(4)]
G3 = christoffel()

def ricci(m, n):
    return sum(G3[l][m][n].diff(C[l]) - G3[l][m][l].diff(C[n]) + sum(G3[l][l][s] * G3[s][m][n] - G3[l][n][s] * G3[s][m][l] for s in range(4)) for l in range(4))
Ric = sp.Matrix(4, 4, lambda m, n: ricci(m, n) if m <= n else 0)
Ric = sp.Matrix(4, 4, lambda m, n: Ric[min(m, n), max(m, n)])
R = sum(gi[i, i] * Ric[i, i] for i in range(4))
Ein = (Ric - g * R / 2)

d = [Psi.diff(c) for c in C]
S = sp.sqrt(-sum(gi[i, i] * d[i]**2 for i in range(4)))       # sqrt(2X)
Pp = sg * S - U(Psi)                                         # mu^2=1
PX = sg / S                                                  # dP/dX
T = sp.Matrix(4, 4, lambda m, n: PX * d[m] * d[n] + g[m, n] * Pp)
eom = sum((root * PX * gi[i, i] * d[i]).diff(C[i]) for i in range(4)) / root - sp.Symbol("UP")
dU = lambda q: q.subs(sp.Derivative(U(Psi), Psi), sp.Symbol("UP"))

def divT(nu):
    Tm = lambda m, n: gi[m, m] * T[m, n]
    return sum(Tm(m, nu).diff(C[m]) for m in range(4)) + sum(G3[m][m][s] * Tm(s, nu) - G3[s][m][nu] * Tm(m, s) for m in range(4) for s in range(4))

def subs_U(q):
    q = q.doit()
    return q.replace(lambda k: isinstance(k, sp.Subs), lambda k: sp.Symbol("UP")).replace(
        lambda k: isinstance(k, sp.Derivative) and k.expr.func == U, lambda k: sp.Symbol("UP"))

out = {}
rng = np.random.default_rng(3)
def numeric_zero(expr, trials=4):
    """Residual at random smooth test functions; exact rational arithmetic is not needed."""
    worst = 0
    for _ in range(trials):
        c = rng.uniform(0.1, 0.5, 12)
        f = {N: 1 + sp.Float(c[0]) * sp.sin(t + 2 * x) / 3, A: 1 + sp.Float(c[1]) * t + sp.Float(c[2]) * sp.cos(x + t) / 3,
             B: 1 + sp.Float(c[3]) * t**2 + sp.Float(c[4]) * sp.sin(x - t) / 3, Psi: 2 * t + sp.Float(c[5]) * sp.sin(x) * sp.cos(t) + t**2 / 5}
        q = expr
        val = q.subs(f).doit().subs({sp.Symbol("UP"): c[6], sg: rng.choice([-1, 1])})
        val = val.replace(lambda k: k.func == U, lambda k: sp.Float(c[7]))
        worst = max(worst, abs(float(sp.N(val.subs({t: 0.3, x: 0.7}), 30))))
    return worst

out["divT_plus_EOM_dPsi_t"] = numeric_zero(subs_U(divT(0)) - eom * d[0])
out["divT_plus_EOM_dPsi_x"] = numeric_zero(subs_U(divT(1)) - eom * d[1])
# metric variation of the reduced action against sqrt(-g)/2 (T-G)^{mm}
L = root * (R / 2 + Pp)
def euler(L, q):
    r = sp.S(0)
    for i in range(0, 3):
        for j in range(0, 3 - i):
            v = q
            term_var = sp.Derivative(q, (t, i), (x, j)) if i and j else (sp.Derivative(q, (t, i)) if i else (sp.Derivative(q, (x, j)) if j else q))
            dL = L.diff(term_var)
            for _ in range(i): dL = -dL.diff(t)
            for _ in range(j): dL = -dL.diff(x)
            r += dL
    return r
Ld = L.doit()
for name, q, idx, dg in (("N", N, (0,), -2 * N), ("A", A, (1,), 2 * A), ("B", B, (2, 3), 2 * B)):
    want = sum(root * gi[i, i]**2 * (T - Ein)[i, i] * dg / 2 for i in idx)
    out[f"vary_{name}"] = numeric_zero(euler(Ld, q) - want)
UPsi = euler(root * Pp, Psi)
out["vary_Psi_minus_EOM"] = numeric_zero(subs_U(UPsi) - eom * root, 3)
print(out)

# FLRW limit
a = sp.Function("a", positive=True)(t); ps = sp.Function("psi")(t); vp = sp.symbols("w", positive=True)
flat = {N: 1, A: a, B: a}
def fl(q):
    return sp.simplify(q.subs(flat).doit().subs(Psi, ps).doit().subs(ps.diff(t), vp).doit())
rho_c, p_c = fl(T[0, 0]), fl(T[1, 1] / A**2)
Hh = a.diff(t) / a
out["FLRW"] = {"rho_cuscuton": str(rho_c), "p_cuscuton": str(p_c), "G00": str(sp.simplify(fl(Ein[0, 0]) / Hh**2)),
               "eom": str(sp.simplify(sum((root * PX * gi[i, i] * d[i]).subs(flat).subs(Psi, ps).doit().diff(C[i]) for i in range(1)) .subs(ps.diff(t), vp).doit() / a**3))}
# so 3H^2=rho+U; -sigma 3H - U' =0 -> sigma=-1: U'=3H; rho+p = sigma*sqrt(2X): NEC violated only for sigma=-1.
print(out["FLRW"])

# U for the law, own route: U_Psi=3H and 2Hdot=-(rho+p)+Psidot with rho(x): solve for dPsi/dx
xx, xs, d0 = sp.symbols("x x_s delta_0", positive=True)
rho = xx + 2 * d0 * xs * (1 - sp.exp(-xx / xs)); H = sp.sqrt(xx * (1 - xx) / 3)
Uu = xx * (1 - xx) - rho
psi_x_from_constraint = Uu.diff(xx) / (3 * H)
w = sp.symbols("w", positive=True)          # rho+p of matter
xdot = -3 * H * w / rho.diff(xx)
psi_dot = 2 * H.diff(xx) * xdot + w
out["dPsi_from_constraint_equals_Raychaudhuri"] = str(sp.simplify(psi_dot - psi_x_from_constraint * xdot))
Psi_dot = sp.simplify(psi_dot)
out["Psidot"] = str(Psi_dot)                 # w*2(x+d0 e^{-x/xs})/(1+2 d0 e^{-x/xs}) >0 on both branches of H
out["Psidot_closed_residual"] = str(sp.simplify(Psi_dot - 2 * w * (xx + d0 * sp.exp(-xx / xs)) / (1 + 2 * d0 * sp.exp(-xx / xs))))

# Period of U in Psi: Delta Psi=(2 pi/sqrt3)(1+2 d0 exp(-1/2xs) I0(1/2xs))
def bess(s): return math.sqrt(s / math.pi) if s < 1e-6 else float(ive(0, 1 / (2 * s)))
def period(D, s): return 2 * math.pi / math.sqrt(3) * (1 + 2 * D * bess(s))
per = []
for D, s in ((1.0, 0.002), (0.3, 0.002), (1.0, 1e-5), (1.0, 1.58e-115)):
    num = None
    if s > 1e-4:
        num = quad(lambda q: 4 / math.sqrt(3) * (math.cos(q)**2 + D * math.exp(-math.cos(q)**2 / s)), 0, math.pi, points=[math.pi / 2], limit=400, epsabs=1e-13)[0]
    per.append({"delta0": D, "x_s": s, "period_closed": period(D, s), "period_quadrature": num,
                "relative_size_of_the_screened_part_of_the_period": 2 * D * bess(s) / (1 + 2 * D * bess(s))})
out["period_of_U_in_Psi"] = per
# five periods: evolve (H,Psi) with a time dependent rho+p and read U from the constraint 3H^2-rho; compare U(Psi) between cycles
D, s = 1.0, 0.002
def f(tt, Y):
    q, P = Y; ww = 1 + 0.6 * math.sin(1.7 * tt) + 0.3 * math.sin(0.31 * tt)   # any positive rho+p
    X = math.cos(q)**2; E = D * math.exp(-X / s)
    return [math.sqrt(3) / 2 * ww / (1 + 2 * E), 2 * ww * (X + E) / (1 + 2 * E)]
sol = solve_ivp(f, (0, 30), [0, 0], method="DOP853", rtol=1e-12, atol=1e-14, max_step=2e-3, dense_output=True)
tt = np.linspace(0, 30, 480001); q, P = sol.sol(tt); X = np.cos(q)**2
UU = -X**2 + 2 * D * s * np.expm1(-X / s)
T0 = period(D, s); n = int(P[-1] // T0)
grid = np.linspace(0.02, 0.98, 97) * T0
from scipy.interpolate import CubicSpline
sp_ = CubicSpline(P, UU)
spread = max(float(np.abs(sp_(grid + j * T0) - sp_(grid)).max()) for j in range(1, n))
slope = sp_(P[100:-100], 1); err = float(np.abs(slope - math.sqrt(3) / 2 * np.sin(2 * q[100:-100])).max())
out["many_cycles"] = {"cycles": n, "Psi_end": float(P[-1]), "min_Psidot": float(np.gradient(P, tt).min()), "max_difference_of_U_between_cycles": spread, "max_error_U_Psi_minus_3H": err}
# regularity at H=0
out["U_second_derivative"] = {"formula": "3(2x-1)/(4(x+delta0 exp(-x/x_s)))", "at_bounce": 0.75, "at_turnaround": "-3/(4 delta0)", "delta0=0": "diverges as -3/(4x): U ~ -|Psi-Psi_t|^(4/3), so the square-root action is singular at the turnaround without screening"}
json.dump(out, open("a1_action.json", "w"), indent=1)
print(json.dumps(out, indent=1))
