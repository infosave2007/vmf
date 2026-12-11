#!/usr/bin/env python3
"""Adversarial independent recomputation of T3 key numbers (own code, different methods)."""
import json, math
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
OUT = Path(__file__).resolve().parent / "v3_independent.json"
R = {}
rng = np.random.default_rng(7)
W0, lam, MN, mom, gw = 859.0, 1.05, 938.918, 782.6, 10.12
gs, q = MN/W0, mom/W0
M = (8*math.pi*6.70883e-45)**-0.5
U0 = lam*W0**4/4
R["inputs"] = dict(gs=gs, q=q, M=M, U0=U0)

# --- V1: T_kk >= 0 by direct numeric stress tensor (no symbolic reuse), random configs incl. Uval arbitrary sign
eta = np.diag([1., -1, -1, -1])
worst = 1e99; maxres = 0
for _ in range(20000):
    w = rng.normal(size=4)*rng.uniform(0, 5); g = rng.normal(size=4)*rng.uniform(0, 5)
    Wv = rng.uniform(0, 3); Uv = rng.normal()*10
    E = rng.normal(size=3); B = rng.normal(size=3)
    F = np.zeros((4, 4)); F[0, 1:] = E
    F[1, 2], F[2, 3], F[3, 1] = -B[2], -B[0], -B[1]
    F = F - F.T
    Fup = eta@F@eta
    L = 0.5*w@eta@w + 0.5*Wv**2*g@eta@g - Uv - 0.25*np.sum(F*Fup)
    T = np.outer(w, w) + Wv**2*np.outer(g, g) - F@eta@F.T - eta*L
    n = rng.normal(size=3); n /= np.linalg.norm(n); k = np.r_[1., n]
    Tkk = k@T@k
    sq = (k@w)**2 + Wv**2*(k@g)**2 + np.sum((E - n*(n@E) + np.cross(n, B))**2)
    maxres = max(maxres, abs(Tkk - sq)/(1+abs(sq))); worst = min(worst, Tkk)
    if _ == 0:
        T00 = T[0, 0]; T00c = 0.5*w@w + 0.5*Wv**2*g@g + Uv + 0.5*(E@E + B@B)
        R["V1_T00_check"] = float(T00 - T00c)
R["V1_NEC"] = dict(max_rel_residual=maxres, min_Tkk=worst)

# --- V2: thermal coefficient from mass-matrix traces (O(2) scalar, 3-pol vector, 2 Dirac)
# Delta V = T^2/24 [sum_bos m^2] + T^2/48 [sum_ferm dof m^2]; W-dependent part
Wt = 1.0
scal = (2*lam*(Wt**2) + 2*lam*Wt**2)   # trace of Hessian minus W-independent part: N lam (W^2-W0^2)+2 lam W^2 -> 4 lam W^2
dV_over_T2W2 = (scal + 3*q**2*Wt**2)/24 + 8*(gs*Wt)**2/48
curv = 2*dV_over_T2W2
T0 = math.sqrt(lam*W0**2/curv)
teq = {}
for g in (25.25, 47.5, 61.75):
    Teq = (30*U0/(math.pi**2*g))**0.25
    teq[g] = dict(Teq=Teq, ratio=(T0/Teq)**4)
R["V2_thermal"] = dict(cT=dV_over_T2W2, T0=T0, teq=teq, E2_over_lam=2*q**3/(4*math.pi)/lam,
                       H_U=math.sqrt(U0/(3*M**2)), ell_km=197.3269804e-15/math.sqrt(U0/(3*M**2))*1e-3,
                       tach_over_H=math.sqrt(lam)*W0/math.sqrt(U0/(3*M**2)))
# also: Gauss energy at n_B>0 diverges as W->0 -> restored W=0 inaccessible at finite baryon density
R["V2_note"] = "contract: homogeneous energy ~ g_omega^2 n_B^2/(2 q^2 W^2) -> no finite-energy W=0 at n_B>0"

# --- V3: k-essence by numeric Legendre (sup over s) and convexity check, plus limit families
def Pnum(X, lam_, W0_=1.0):
    s = np.linspace(0, 50, 200001)
    return np.max(s*X - lam_*(s - W0_**2)**2/4)
Xs = np.linspace(0.01, 5, 60)
res_P = 0; minPX = 1e9; minPXX = 1e9
for lam_ in (1e-2, 1.05, 1e2):
    P = np.array([Pnum(X, lam_) for X in Xs])
    Pan = Xs + Xs**2/lam_
    mask = (1 + 2*Xs/lam_) < 50
    res_P = max(res_P, float(np.max(np.abs(P - Pan)[mask]/Pan[mask])))
    d1 = np.diff(P)/np.diff(Xs); d2 = np.diff(d1)
    minPX = min(minPX, d1.min()); minPXX = min(minPXX, d2.min())
R["V3_kessence"] = dict(max_rel_dev_numeric_vs_analytic=res_P, min_PX=float(minPX), min_PXX_discrete=float(minPXX),
                        cuscuton_rho_plus_p="2X P_X = -mu2 sqrt(2X) <0 for P=-mu2 sqrt(2X)")

# --- V4: flat FLRW: Hdot from Einstein eq with own rho,p; random states; check Hdot<=0 always
def comps(a, w, wd, r0, n0, Mr):
    nB = n0/a**3
    rV = gw**2*nB**2/(2*q**2*w**2) if n0 > 0 else 0.
    rho = 0.5*wd**2 + rV + lam*(w*w-1)**2/4 + gs*w*nB + r0/a**4
    p = 0.5*wd**2 + rV - lam*(w*w-1)**2/4 + r0/(3*a**4)
    return rho, p
mx = -1e9
for _ in range(100000):
    a = 10**rng.uniform(-3, 1); w = rng.uniform(0.01, 5); wd = rng.normal()*rng.uniform(0, 3)
    r0 = 10**rng.uniform(-5, 2); n0 = 10**rng.uniform(-5, 1)*(rng.random() < .7)
    rho, p = comps(a, w, wd, r0, n0, 1.)
    mx = max(mx, -(rho+p)/rho)
R["V4_flat_state_scan"] = dict(states=100000, max_Hdot_over_rho_over_2M2=mx)
# a few own ODE runs, contracting, check H never crosses zero
flips = 0; mxode = -1e9
for _ in range(60):
    Mr = rng.choice([3., 10.]); w = rng.uniform(0.05, 3); wd = rng.uniform(-2, 2)
    r0 = 10**rng.uniform(-3, 1); n0 = 10**rng.uniform(-4, 0)
    rho0, _p = comps(1, w, wd, r0, n0, Mr)
    H0 = -math.sqrt(rho0/(3*Mr**2))
    def rhs(t, y):
        lna, H, w, wd = y; a = math.exp(lna)
        rho, p = comps(a, w, wd, r0, n0, Mr); nB = n0/a**3
        F = -lam*w*(w*w-1) - gs*nB + gw**2*nB**2/(q**2*w**3)
        return [H, -(rho+p)/(2*Mr**2), wd, -3*H*wd + F]
    def ev(t, y, _r=rho0):
        return 1e8 - comps(math.exp(y[0]), y[2], y[3], r0, n0, Mr)[0]/_r
    ev.terminal = True
    try:
        sol = solve_ivp(rhs, (0, 500/abs(H0)), [0, H0, w, wd], rtol=1e-9, atol=1e-12, events=ev, method="DOP853")
    except Exception as exc:
        print("ode fail", exc); continue
    if np.any(sol.y[1] > 0): flips += 1
    rr = [comps(math.exp(sol.y[0, j]), sol.y[2, j], sol.y[3, j], r0, n0, Mr) for j in range(sol.y.shape[1])]
    mxode = max(mxode, max(-(r+p)/r for r, p in rr))
R["V4_flat_ode"] = dict(runs=60, flips=flips, max_Hdot_scaled=mxode)

# --- V5: closed universe, averaged EOS via direct period-averaging (time integration of oscillator)
def w_avg(e):
    # integrate x'' = -dU/dx with U=(x^2-1)^2 starting at turning point, average xdot^2 over long time
    if e < 1:
        x0 = math.sqrt(1 + math.sqrt(e))
    else:
        x0 = math.sqrt(1 + math.sqrt(e))
    f = lambda t, y: [y[1], -4*y[0]*(y[0]**2-1), y[1]**2]
    # half period event: velocity returns to zero
    ev = lambda t, y: y[1] if t > 1e-6 else -1.0
    ev.direction = 1; ev.terminal = True
    sol = solve_ivp(f, (0, 1e4), [x0, 0., 0.], rtol=1e-12, atol=1e-14, events=ev, method="DOP853")
    tp = sol.t_events[0][0]; kin = sol.y_events[0][0][2]
    return kin/tp/e - 1
def growth(eb):
    def f(N, y):
        e = math.exp(y[0]); w = w_avg(e)
        return [-3*(1+w), -1-3*w]
    ev = lambda N, y: y[1] if N > 1e-6 else 1.0
    ev.terminal = True; ev.direction = -1
    if w_avg(eb) >= -1/3: return 1.0
    sol = solve_ivp(f, (0, 1), [math.log(eb), 0.], rtol=1e-7, atol=1e-10, events=ev, max_step=2e-3)
    return math.exp(sol.t_events[0][0])
ebs = [1-1e-4, 1-1e-6, 1-1e-8, 1+1e-6, 1.005, 1.01, 1.015, 1.017, 1.018]
R["V5_closed_avg"] = {f"{e:.10g}": growth(e) for e in ebs}
R["V5_w_window"] = {"w(0.975)": w_avg(0.975), "w(1.0185)": w_avg(1.0185), "w(1-1e-4)": w_avg(1-1e-4)}
# direct full ODE at larger M/W0 (scale check toward physical limit), start W=1e-2 at rest at H=0, k=+1
def closed_direct(Mr, w0):
    rho0 = lam*(w0**2-1)**2/4; a0 = math.sqrt(3*Mr**2/rho0)
    def rhs(t, y):
        a, ad, w, wd = y
        rho = .5*wd**2 + lam*(w*w-1)**2/4; p = .5*wd**2 - lam*(w*w-1)**2/4
        return [ad, -a*(rho+3*p)/(6*Mr**2), wd, -3*ad/a*wd - lam*w*(w*w-1)]
    Hs = math.sqrt(rho0/(3*Mr**2))
    ev = lambda t, y: y[1] if t > 1e-3/Hs else 1.0
    ev.terminal = True; ev.direction = -1
    sol = solve_ivp(rhs, (0, 20/Hs), [a0, 0, w0, 0], rtol=1e-11, atol=1e-13*a0, events=ev, method="DOP853", max_step=0.05)
    return float(sol.y[0].max()/a0)
R["V5_direct"] = {f"M/W0={m}": closed_direct(m, 1e-2) for m in (30., 100.)}
# --- V6 large-field threshold in scale-free units (W in M, t in 1/(sqrt(lam) M)), pure quartic
def lf(wb):
    rho0 = wb**4/4; a0 = math.sqrt(3/rho0)
    def rhs(t, y):
        a, ad, w, wd = y
        rho = .5*wd**2 + w**4/4; p = .5*wd**2 - w**4/4
        return [ad, -a*(rho+3*p)/6, wd, -3*ad/a*wd - w**3]
    g10 = lambda t, y: y[0] - 10*a0; g10.terminal = True
    cr = lambda t, y: y[0] - a0/30; cr.terminal = True
    sol = solve_ivp(rhs, (0, 1e5), [a0, 0, wb, 0], rtol=1e-10, atol=1e-12, events=[g10, cr], method="DOP853")
    return len(sol.t_events[0]) > 0
lo, hi = 5., 6.5
for _ in range(14):
    mid = .5*(lo+hi)
    if lf(mid): hi = mid
    else: lo = mid
R["V6_large_field"] = dict(threshold_W_over_M=hi, rho_over_M4=lam*hi**4/4)
# --- V7 misc
R["V7"] = dict(Pzeta=lam*(2*math.sqrt(2))**6/(768*math.pi**2), loop=12*U0/(48*math.pi**2*M**4),
               ratio_UW0=U0/(-(U0/2)**2/U0), ratio_W04=U0/(-(W0**4/2)**2/W0**4))
OUT.write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
