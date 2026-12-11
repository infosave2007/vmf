"""Independent check: EiBI FLRW from the field equations (sympy Ricci of q), sign of kappa, bounce density, Hdot_B,
apparent sound speeds. Units: 8 pi G = 1, rho_c = 1 (=> |kappa| = 1 and ell^2 = 3)."""
import sympy as sp, numpy as np, json
from scipy.optimize import brentq
t = sp.symbols('t')
k, w, x = sp.symbols('k w x', real=True)    # k = 8 pi G kappa (signed), rho in rho_c units
# map from sqrt|q| q^{mn} = sqrt|g| (g^{mn} - k T^{mn}) (own derivation)
def map_(rho, p, kk):
    A = 1 + kk*rho; B = 1 - kk*p
    U = B**sp.Rational(3, 2)/sp.sqrt(A)          # -q_00 / -g_00
    bb = sp.sqrt(A*B)                           # q_ii / g_ii
    return U, bb
# Friedmann for q via sympy Ricci; verify that q_mn = g_mn + kappa R_mn(q) is satisfied given H^2(rho)
def ricci_diag(Uf, bf):
    # metric diag(-U, b^2, b^2, b^2) with U(t), b(t) functions
    coords = sp.symbols('t x1 x2 x3')
    tt = coords[0]
    U = sp.Function('U')(tt); b = sp.Function('b')(tt)
    g = sp.diag(-U, b**2, b**2, b**2); gi = g.inv()
    n = 4
    Gam = [[[sum(gi[a, d]*(sp.diff(g[d, bq], coords[c]) + sp.diff(g[d, c], coords[bq]) - sp.diff(g[bq, c], coords[d])) for d in range(n))/2
             for c in range(n)] for bq in range(n)] for a in range(n)]
    def Ric(m, nn):
        return sp.simplify(sum(sp.diff(Gam[a][m][nn], coords[a]) for a in range(n)) - sum(sp.diff(Gam[a][m][a], coords[nn]) for a in range(n))
                           + sum(Gam[a][a][d]*Gam[d][m][nn] - Gam[a][nn][d]*Gam[d][m][a] for a in range(n) for d in range(n)))
    return Ric(0, 0), Ric(1, 1), U, b, tt
R00, R11, Uf, bf, tt = ricci_diag(None, None)
out = {}
def H2_formula(xv, wv, kv):
    # own derivation: H_q^2 = rho_q/3 (8piG=1) with H_q = (1/sqrt U) d ln b_q/dt, b_q = a [(1+k rho)(1-k p)]^{1/4}
    rho = xv; p = wv*xv
    A = 1 + kv*rho; B = 1 - kv*p
    tau = 1/np.sqrt(A*B**3)
    rq = (1 - tau)/kv + tau*(rho + 3*p)/2
    U = B**1.5/np.sqrt(A)
    br = 1 - 0.75*(1 + wv)*kv*rho*(1/A - wv/B)
    return rq/3*U/br**2
# residual check of the full field equation on the numerical solution (independent of H2 formula? we use it to build the solution,
# then check q = g + kappa R(q) componentwise with Ricci of q computed by sympy, derivatives by finite differences of the exact a(t))
from scipy.integrate import solve_ivp
def check_residual(wv, kv, x0=0.3):
    # integrate in ln a backwards toward the bounce; use x as clock: dx/dt = -3(1+w) x H
    def rhs(tv, y):
        lna = y[0]; xv = np.exp(-3*(1+wv)*lna)
        H2 = H2_formula(xv, wv, kv)
        return [-np.sqrt(max(H2, 0))]           # contracting
    a0 = x0**(-1/(3*(1+wv)))
    sol = solve_ivp(rhs, [0, 0.5], [np.log(a0)], dense_output=True, rtol=1e-12, atol=1e-14)
    res = []
    for tv in np.linspace(0.05, 0.3, 6):
        h = 1e-4
        def qcomp(tq):
            lna = sol.sol(tq)[0]; a = np.exp(lna); xv = np.exp(-3*(1+wv)*lna)
            A = 1 + kv*xv; B = 1 - kv*wv*xv
            return B**1.5/np.sqrt(A), a*(A*B)**0.25, a
        vals = {}
        for j, s in enumerate([-2, -1, 0, 1, 2]):
            vals[s] = qcomp(tv + s*h)
        U0, b0, a0_ = vals[0]
        dU = (vals[-2][0] - 8*vals[-1][0] + 8*vals[1][0] - vals[2][0])/(12*h)
        db = (vals[-2][1] - 8*vals[-1][1] + 8*vals[1][1] - vals[2][1])/(12*h)
        ddb = (-vals[-2][1] + 16*vals[-1][1] - 30*b0 + 16*vals[1][1] - vals[2][1])/(12*h*h)
        subs = {sp.Derivative(Uf, tt): dU, sp.Derivative(bf, (tt, 2)): ddb, sp.Derivative(bf, tt): db}
        r00 = float(R00.subs(subs).subs({Uf: U0, bf: b0}))
        r11 = float(R11.subs(subs).subs({Uf: U0, bf: b0}))
        kappa = kv   # 8piG = 1 -> kappa = k
        # q_00 = -U, g_00 = -1 ; q_11 = b^2, g_11 = a^2
        e0 = (-U0) - (-1) - kappa*r00
        e1 = b0**2 - a0_**2 - kappa*r11
        res.append(max(abs(e0)/U0, abs(e1)/b0**2))
    return max(res)
for wv in (0.0, 1/3, 1.0):
    out[f"residual_w{wv:.3f}_kneg"] = check_residual(wv, -1.0)
    out[f"residual_w{wv:.3f}_kpos"] = check_residual(wv, +1.0)
# bounce: kappa<0
for wv, name in ((0.0, "dust"), (1/3, "radiation"), (1.0, "stiff")):
    xs = np.array([0.5, 0.9, 0.99, 0.999, 0.9999, 1 - 1e-6])
    H2n = [H2_formula(xv, wv, -1.0) for xv in xs]
    # Hdot = -(3/2)(1+w) x dH^2/dx (8piG=1, rho_c=1); in units of c^2/ell^2 = 1/3 multiply by 3
    def Hd(xv, dx=1e-7):
        return -(1.5*(1 + wv)*xv*(H2_formula(xv, wv, -1.0) - H2_formula(xv - dx, wv, -1.0))/dx)
    out[f"kneg_{name}"] = {"H2_over_GR_at": dict(zip(map(str, xs), [h/(xv/3) for h, xv in zip(H2n, xs)])),
                           "Hdot_B_in_c2_over_ell2": [3*Hd(1 - e) for e in (1e-4, 1e-6, 1e-8)]}
    # kappa > 0: largest x where H^2 -> 0 ?
    xmax = 1e8 if wv == 0 else 1/wv
    xl = [xmax*f for f in (0.1, 0.5, 0.9, 0.99, 0.999999)] if wv > 0 else [1, 10, 1e3, 1e6, 1e8]
    out[f"kpos_{name}_H2_in_c2_over_ell2"] = {f"{xv:.6g}": 3*H2_formula(xv, wv, +1.0) for xv in xl}
# c_q^2 of apparent fluid (kappa<0)
def cq2(xv, wv, kv=-1.0, d=1e-7):
    def rp(xx):
        rho = xx; p = wv*xx; A = 1 + kv*rho; B = 1 - kv*p; tau = 1/np.sqrt(A*B**3)
        return (1 - tau)/kv + tau*(rho + 3*p)/2, (tau - 1)/kv + tau*(rho - p)/2
    r1, p1 = rp(xv - d); r2, p2 = rp(xv + d)
    return (p2 - p1)/(r2 - r1)
out["dust_cq2_over_x"] = {str(xv): cq2(xv, 0.0)/xv for xv in (1e-3, 0.1, 0.5, 0.9)}
out["rad_cq2_zero_x"] = brentq(lambda xv: cq2(xv, 1/3), 0.05, 0.99)
out["stiff_cq2_zero_x"] = brentq(lambda xv: cq2(xv, 1.0), 0.05, 0.99)
# T_max, kappa
HBARC = 197.3269804; rhoc_MeV4 = 1.4292e11
for gs in (61.75, 106.75):
    out[f"Tmax_MeV_g{gs}"] = (30*rhoc_MeV4/(np.pi**2*gs))**0.25
G = 6.67430e-11; c = 299792458.0
rho_mass = rhoc_MeV4/HBARC**3*1.602176634e-13*1e45/c**2
ell = np.sqrt(3*c**2/(8*np.pi*G*rho_mass))
out["rho_c_kg_m3"] = rho_mass; out["ell_km"] = ell/1e3; out["kappa_geom_km2"] = ell**2/3/1e6
out["G_kappa_geom_SI"] = G*ell**2/3; out["8piG_kappa_geom_SI"] = 8*np.pi*G*ell**2/3
out["BBN_dH_over_H_T1MeV"] = -(16/27)*((np.pi**2/30)*10.75*1.0/rhoc_MeV4)**2
print(json.dumps(out, indent=1))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
