#!/usr/bin/env python3
"""Verifier V2: dynamics of the marginally bound dust ball in the KSWE/qOS effective equations
(PG gauge, ell = 1):  d_t B + d_x F = 0,  F = x^3 sin^2(theta)/2 = m,  theta = B/x^2,  v = dF/dB = x sin(2 theta)/2.

Independent of d2_dynamics.py:
  (a) shell-crossing criterion re-derived in closed form:  m t_b' = (1/3) (dq/dln m)/sqrt(q-1),
      q = rho_c/rho_bar(m) on any early slice  ->  crossing iff  -dln rho_bar/dln m > 2 sqrt(q-1)/q ;
      evaluated analytically (no finite differences) on profiles different from the builder's.
  (b) Finite-volume scheme with the Engquist-Osher flux (not Godunov) and two different interface
      reconstructions: 'theta' (theta frozen, not well balanced) and 'wb' (m and quarter-branch kept).
  (c) Rankine-Hugoniot shock path with analytic homogeneous interior, integrated in ln(tau).
Outputs v2_results.json.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
ELLC = ELL_KM/299792.458
MS = {"3": 3*GM_SUN_KM/ELL_KM, "10": 10*GM_SUN_KM/ELL_KM, "1e6": 1e6*GM_SUN_KM/ELL_KM}
HP = math.pi/2


def horizons(M):
    f = lambda x: 1 - 2*M/x + 4*M**2/x**4
    xm = (8*M)**(1/3)
    if f(xm) >= 0:
        return None, None
    return brentq(f, xm, 2*M + 5), brentq(f, (2*M)**(1/3), xm)


# ------------------------------------------------------------------ (a) shell crossing
def shell_crossing(M, profile, Rs):
    """initial slice (rho << rho_c) with areal radius r; density profile rho(r) on [0, Rs]."""
    from scipy.special import erf
    k = math.pi/Rs
    if profile == "polytrope_n1":          # rho ~ sin(k r)/(k r), analytic enclosed mass
        rho = lambda r: np.sin(k*r)/(k*r)
        mfun = lambda r: 4*np.pi*(np.sin(k*r) - k*r*np.cos(k*r))/k**3
    elif profile == "gaussian_core":       # rho ~ exp(-(r/a)^2) - exp(-(Rs/a)^2), a = 0.4 Rs
        a = 0.4*Rs; c = math.exp(-(Rs/a)**2)
        rho = lambda r: np.exp(-(r/a)**2) - c
        mfun = lambda r: 4*np.pi*(a**3*(math.sqrt(math.pi)/4*erf(r/a) - (r/(2*a))*np.exp(-(r/a)**2)) - c*r**3/3)
    elif profile == "uniform_core_5pct_gradient":  # rho = 1 - 0.05 (r/R)^2
        rho = lambda r: 1 - 0.05*(r/Rs)**2
        mfun = lambda r: 4*np.pi*(r**3/3 - 0.05*r**5/(5*Rs**2))
    else:
        raise ValueError
    rr = Rs*np.logspace(-4, -1e-9, 200001)
    norm = M/mfun(Rs)
    m = mfun(rr)*norm
    # series near the centre to avoid cancellation: m ~ (4 pi/3) rho(0) r^3 (1 - eps)
    rho_n = rho(rr)*norm
    rho_bar = 3*m/(4*np.pi*rr**3)
    q = rr**3/(2*m)                                # rho_c/rho_bar (rho_c = 3/(8 pi))
    # analytic d ln rho_bar / d ln m = (dm/m)/(dln m) ... : d ln rho_bar/d ln r = 3 (rho/rho_bar - 1); d ln m/d ln r = 3 rho/rho_bar
    dlnrb_dlnm = (rho_n/rho_bar - 1)/(rho_n/rho_bar)
    dq_dlnm = -q*dlnrb_dlnm
    mtbp = (dq_dlnm/3)/np.sqrt(q - 1)
    tb = (2/3)*np.sqrt(q - 1)
    cross = mtbp > 2/3
    rp, rm = horizons(M)
    out = {"profile": profile, "R_initial_over_M": Rs/M, "q_center": float(q[1]), "q_edge": float(q[-1])}
    if not cross.any():
        out["crossing"] = False
        return out
    tau_x = np.where(cross, mtbp - np.sqrt(np.clip(mtbp**2 - 4/9, 0, None)), np.inf)
    tfirst = tb + tau_x
    i = int(np.argmin(tfirst))
    out.update({"crossing": True, "mass_fraction_crossing": float(np.trapezoid(cross.astype(float), m)/M),
                "first_shell_m_over_M": float(m[i]/M), "tau_after_own_bounce_ell": float(tau_x[i]),
                "tau_after_own_bounce_us": float(tau_x[i]*ELLC*1e6),
                "R_at_crossing_ell": float((2*m[i] + 4.5*m[i]*tau_x[i]**2)**(1/3)), "r_minus_ell": rm,
                "crossing_inside_r_minus": bool((2*m[i] + 4.5*m[i]*tau_x[i]**2)**(1/3) < rm) if rm else None})
    return out


# ------------------------------------------------------------------ (b) finite volume, Engquist-Osher
def Fth(th, x):
    return 0.5*x**3*np.sin(th)**2


def n_odd(p, q):
    return np.where(q < p, 0, np.floor((q + 1)/2) - np.floor(p/2))


def negvar(a, b, x):
    """sum of decreases of F(theta) = x^3 sin^2/2 along theta from a to b (a <= b); returns <= 0."""
    ja, jb = np.floor(a/HP), np.floor(b/HP)
    Fa, Fb, Fm = Fth(a, x), Fth(b, x), 0.5*x**3
    same = ja == jb
    oa, ob = (ja % 2 == 1), (jb % 2 == 1)
    single = np.where(oa, Fb - Fa, 0.0)
    first = np.where(oa, -Fa, 0.0)
    last = np.where(ob, Fb - Fm, 0.0)
    mid = -Fm*n_odd(ja + 1, jb - 1)
    return np.where(same, single, first + mid + last)


def eo_flux(thL, thR, x):
    up = thL <= thR
    lo, hi = np.minimum(thL, thR), np.maximum(thL, thR)
    nv = negvar(lo, hi, x)
    G = Fth(thL, x) + np.where(up, nv, -nv)
    # max wave speed on the interval
    has = np.floor((hi - math.pi/4)/HP) >= np.ceil((lo - math.pi/4)/HP)
    sp = np.where(has, 0.5*x, np.maximum(np.abs(0.5*x*np.sin(2*thL)), np.abs(0.5*x*np.sin(2*thR))))
    return G, sp


def face_theta(th, xc, xf, mode):
    if mode == "theta":
        return th
    m = Fth(th, xc)
    s = np.sqrt(np.clip(2*m/xf**3, 0, 1))
    j = np.floor(th/HP)
    return np.where(j % 2 == 0, j*HP + np.arcsin(s), j*HP + np.arccos(s))


def fv_run(M, dx, mode, R0fac=4.0, cfl=0.4):
    rp, rm = horizons(M)
    X = 2.2*rp + 4
    N = int(round(X/dx)); dx = X/N
    xe = np.linspace(0, X, N + 1); xc = 0.5*(xe[1:] + xe[:-1]); xf = xe[1:-1]
    R0 = R0fac*M
    m0 = np.where(xc < R0, M*(xc/R0)**3, M)
    th = -np.arcsin(np.sqrt(2*m0/xc**3))
    B = xc**2*th
    tb = math.sqrt((R0**3 - 2*M)/(4.5*M))
    t_hor = tb - math.sqrt((rp**3 - 2*M)/(4.5*M))
    t_end = tb + 1.3*8*math.pi*M**2/3 + 30
    t = 0.0; on = off = None; nstep = 0; samples = []
    nxt = 0.0
    while t < t_end:
        th = B/xc**2
        tl = face_theta(th[:-1], xc[:-1], xf, mode); tr = face_theta(th[1:], xc[1:], xf, mode)
        G, sp = eo_flux(tl, tr, xf)
        Fall = np.concatenate([[0.0], G, [M]])
        smax = max(sp.max(), np.abs(0.5*xc*np.sin(2*th)).max())
        dt = cfl*dx/smax
        B = B - dt/dx*np.diff(Fall)
        t += dt; nstep += 1
        th = B/xc**2
        v = 0.5*xc*np.sin(2*th)
        trapped = bool((v < -1).any())
        if trapped and on is None:
            on = t
        if on is not None and off is None and t > tb and not trapped:
            off = t
            break
        if t >= nxt:
            m = Fth(th, xc)
            k = int(np.argmax(m > 0.5*M))
            samples.append({"t_minus_tb": t - tb, "x_m50": float(xc[k]), "m_at_center_region": float(m[N//20]/M),
                            "theta_min_over_pi": float(th.min()/math.pi), "mass_err": float(m[-1]/M - 1)})
            nxt += max(1.0, (t_end)/60)
    life = (off - on) if (on and off) else None
    return {"M_ell": M, "mode": mode, "dx": dx, "N": N, "steps": nstep, "t_bounce": tb,
            "t_horizon_analytic": t_hor, "t_trap_on": on, "t_trap_off": off, "lifetime_ell": life,
            "lifetime_over_8piM2_3": life/(8*math.pi*M**2/3) if life else None,
            "lifetime_ms": life*ELLC*1e3 if life else None, "samples": samples}


# ------------------------------------------------------------------ (c) RH path
def rh(M, tau0=1e-4):
    rp, rm = horizons(M)
    Rb = (2*M)**(1/3)

    def R(tau):
        return (2*M + 4.5*M*tau**2)**(1/3)

    def jump(tau, x):
        Rt = R(tau)
        mL = M*min(x/Rt, 1.0)**3
        thL = -math.pi + math.asin(math.sqrt(min(2*M/Rt**3, 1.0)))  # interior, expanding branch
        thR = -math.asin(math.sqrt(min(2*M/x**3, 1.0)))              # vacuum, infalling PG
        s = (M - mL)/(x**2*(thR - thL))
        return s, mL, thL, thR

    def rhs(lt, y):
        tau = math.exp(lt)
        s = jump(tau, y[0])[0]
        return [tau*s]

    ev = lambda lt, y: y[0] - rp
    ev.terminal = True
    sol = solve_ivp(rhs, [math.log(tau0), math.log(10*M**2 + 1e3)], [R(tau0)], events=ev, method="LSODA",
                    rtol=1e-11, atol=1e-12, dense_output=True)
    tau_end = math.exp(sol.t_events[0][0])
    tau_h = math.sqrt((rp**3 - 2*M)/(4.5*M))
    T = tau_end + tau_h
    # Lax check along the path
    lax = []
    for lt in np.linspace(math.log(tau0)*0.999, math.log(tau_end), 300):
        x = float(sol.sol(lt)[0]); tau = math.exp(lt)
        s, mL, thL, thR = jump(tau, x)
        vL, vR = 0.5*x*math.sin(2*thL), 0.5*x*math.sin(2*thR)
        lax.append(vL > s > vR)
    # late-time asymptote x^3 = 3 M tau/pi
    return {"M_ell": M, "r_plus": rp, "r_minus": rm, "R_b": Rb, "tau_horizon_before_bounce": tau_h,
            "tau_shock_at_r_plus": tau_end, "lifetime_ell": T, "lifetime_over_8piM2_3": T/(8*math.pi*M**2/3),
            "lifetime_s": T*ELLC, "lax_fraction_ok": float(np.mean(lax)),
            "x_end_check_asymptote": (3*M*tau_end/math.pi)**(1/3)/rp}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "ac"
    out_path = HERE/("v2_results.json" if "b" not in part else "v2_fv_" + "_".join(a.replace(":", "-") for a in sys.argv[2:]) + ".json")
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    if "a" in part:
        rows = []
        for k, M in MS.items():
            for prof in ("polytrope_n1", "gaussian_core", "uniform_core_5pct_gradient"):
                for Rfac in (5.0, 20.0):
                    r = shell_crossing(M, prof, Rfac*M)
                    r["M_key"] = k
                    rows.append(r)
        res["a_shell_crossing"] = rows
    if "c" in part:
        res["c_rankine_hugoniot"] = {k: rh(M) for k, M in MS.items()}
        res["c_tau0_sensitivity_3Msun"] = {str(t0): rh(MS["3"], t0)["lifetime_ell"] for t0 in (1e-2, 1e-3, 1e-5)}
    if "b" in part:
        runs = res.get("b_finite_volume", [])
        spec = sys.argv[2:] if len(sys.argv) > 2 else []
        for sdesc in spec:
            key, dx, mode = sdesc.split(":")
            t0 = time.time()
            r = fv_run(MS[key], float(dx), mode)
            r["wall_s"] = time.time() - t0
            r["key"] = key
            print({kk: r[kk] for kk in r if kk != "samples"}, flush=True)
            runs.append(r)
        res["b_finite_volume"] = runs
    out_path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "b_finite_volume"}, indent=1, default=float))


if __name__ == "__main__":
    main()
