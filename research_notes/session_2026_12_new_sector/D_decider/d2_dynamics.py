#!/usr/bin/env python3
"""D2: dynamics of a marginally bound (E = 0) dust ball through the bounce in the only formulation
that carries the qOS exterior: the KSWE/qOS effective LTB equations in Painleve-Gullstrand gauge
(no covariant formulation survived D1).  Units ell = 1 (= 2.2017 km), G = c = 1, ell/c = 7.344 us.

    d_t B + d_x F(B, x) = 0,  F = x^3 sin^2(theta)/2 = m (mass function),  theta = B/x^2,
    characteristic speed = dust velocity v = dF/dB = x sin(2 theta)/2,  metric ds^2 = -dt^2 + (dx - v dt)^2 + x^2 dOmega^2.

Part A (analytic): every shell obeys Rdot^2 = (2m/R)(1 - 2m/R^3) =>  R^3 = 2m + (9/2) m (t - t_b(m))^2.
    Shell crossing dR/dm = 0  <=>  tau^2 - 2 m t_b' tau + 4/9 = 0 ,  tau = t - t_b(m):
    exists iff m t_b'(m) > 2/3.  Homogeneous ball: t_b' = 0, no dust-dust crossing.
    Realistic profiles: t_b(m) from initial data, crossing time vs time to reach r_- .
Part B (numerical): Godunov (exact Riemann flux for the non-convex F) with well-balanced
    reconstruction (m and branch kept to the interface), homogeneous OS ball of mass M:
    shock formation, shock path, horizon formation, trapped-region disappearance.
Part C (semi-analytic): Rankine-Hugoniot path of the shock with the analytic dust interior, and
    an Oleinik admissibility check of that shock along the path. M = 3, 10, 1e6 Msun.
"""
import json, math, time, sys
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ELL_KM = 2.2016728785467903
GM_SUN_KM = 1.476625038050125
ELL_C_S = ELL_KM/299792.458
MS = {"3": 3*GM_SUN_KM/ELL_KM, "10": 10*GM_SUN_KM/ELL_KM, "1e6": 1e6*GM_SUN_KM/ELL_KM}


def horizons(M):
    """roots of f = 1 - 2M/x + 4M^2/x^4  (ell = 1)."""
    f = lambda x: 1 - 2*M/x + 4*M**2/x**4
    xmin = (8*M)**(1/3)        # minimum of f: f'(x)=0 -> 2M/x^2 = 16 M^2/x^5 -> x^3 = 8M
    if f(xmin) >= 0:
        return None, None
    rp = brentq(f, xmin, 2*M + 1)
    rm = brentq(f, 1e-9 + (2*M)**(1/3)*0.999, xmin) if f((2*M)**(1/3)*0.999) > 0 else brentq(f, 1e-6, xmin)
    return rp, rm


# ---------------------------------------------------------------- Part A
def part_A():
    t, m, tb, ell = sp.symbols("t m t_b ell", positive=True)
    R = (2*m*ell**2 + sp.Rational(9, 2)*m*(t - tb)**2)**sp.Rational(1, 3)
    res = sp.simplify(sp.diff(R, t)**2 - (2*m/R)*(1 - 2*m*ell**2/R**3))
    out = {"analytic_solution": "R^3 = 2 m ell^2 + (9/2) m (t - t_b(m))^2", "residual": str(res)}
    # crossing condition
    tbf = sp.Function("t_b")(m)
    R3 = 2*m*ell**2 + sp.Rational(9, 2)*m*(t - tbf)**2
    out["dR3_dm"] = str(sp.expand(sp.diff(R3, m)))
    out["criterion"] = "shell crossing after bounce iff m t_b'(m) > 2 ell/3; first crossing at tau = m t_b' - sqrt((m t_b')^2 - 4 ell^2/9)"
    rows = []
    for key, M in MS.items():
        rp, rm = horizons(M)
        for prof in ("tophat_smoothed_w=0.02R", "parabolic"):
            R0 = 3.0*M                      # outer radius at t = 0 (as in B4)
            r = np.linspace(1e-4, 1.6*R0 if prof.startswith("tophat") else R0, 40001)
            if prof.startswith("tophat"):
                w = 0.02*R0
                rho_shape = 1/(1 + np.exp((r - R0)/w))
            else:
                rho_shape = 1 - (r/R0)**2
            # Areal radius at t=0 = r (flat slice for E=0); m(r) = int 4 pi rho r^2 dr, normalised to M
            dm = 4*np.pi*rho_shape*r**2
            mm = np.concatenate([[0], np.cumsum(0.5*(dm[1:] + dm[:-1])*np.diff(r))])
            mm *= M/mm[-1]
            sel = (mm > 1e-6*M) & (mm < (1 - 1e-6)*M)
            mm, rr = mm[sel], r[sel]
            q = rr**3/(2*mm)                     # rho_c / rho_bar(m)
            tb = np.sqrt((rr**3 - 2*mm)/(4.5*mm))  # bounce time of each shell (t=0 initial slice)
            lnm = np.log(mm)
            dtb = np.gradient(tb, lnm)           # m t_b'
            cross = dtb > 2/3
            tau_x = np.where(cross, dtb - np.sqrt(np.clip(dtb**2 - 4/9, 0, None)), np.nan)
            # time after own bounce for a shell to reach the static inner horizon r_- (qOS continuation)
            if rm is not None:
                tau_rm = np.sqrt(np.clip((rm**3 - 2*mm)/(4.5*mm), 0, None))
            else:
                tau_rm = np.full_like(mm, np.nan)
            frac = float(np.mean(cross))
            mass_frac = float(np.trapezoid(cross.astype(float), mm)/M) if hasattr(np, "trapezoid") else float(np.trapz(cross.astype(float), mm)/M)
            i_first = np.nanargmin(np.where(cross, tb + tau_x, np.inf)) if cross.any() else None
            row = {"M_key": key, "M_ell": M, "profile": prof, "q_center": float(q[0]), "q_edge": float(q[-1]),
                   "mass_fraction_with_crossing": mass_frac}
            if i_first is not None:
                row.update({"first_crossing_t_ell": float(tb[i_first] + tau_x[i_first]),
                            "first_crossing_shell_m_over_M": float(mm[i_first]/M),
                            "its_bounce_t_ell": float(tb[i_first]),
                            "tau_after_bounce_ell": float(tau_x[i_first]),
                            "tau_after_bounce_us": float(tau_x[i_first]*ELL_C_S*1e6),
                            "tau_to_reach_r_minus_ell": float(tau_rm[i_first]) if rm else None,
                            "crossing_before_r_minus": bool(tau_x[i_first] < tau_rm[i_first]) if rm else None,
                            "median_tau_x_over_tau_rminus": float(np.nanmedian(tau_x[cross]/np.where(tau_rm[cross] > 0, tau_rm[cross], np.nan))) if rm else None,
                            "center_bounce_t_ell": float(tb[0]), "edge_bounce_t_ell": float(tb[-1])})
            rows.append(row)
    out["profiles"] = rows
    return out


# ---------------------------------------------------------------- Part B: Godunov
def F(th, x):
    return 0.5*x**3*np.sin(th)**2


def recon(B, xc, xi):
    th = B/xc**2
    m = F(th, xc)
    s2 = np.clip(2*m/xi**3, 0, 1)
    a = np.arcsin(np.sqrt(s2))
    k = np.floor(-th/np.pi)
    r = -th - k*np.pi
    thi = np.where(r <= np.pi/2, -a, -(np.pi - a)) - k*np.pi
    return thi            # theta at interface


def godunov_flux(thL, thR, x):
    FL, FR = F(thL, x), F(thR, x)
    lo, hi = np.minimum(thL, thR), np.maximum(thL, thR)
    has_zero = np.floor(hi/np.pi)*np.pi >= lo               # k pi inside
    has_max = np.floor((hi - np.pi/2)/np.pi)*np.pi + np.pi/2 >= lo
    fmin = np.where(has_zero, 0.0, np.minimum(FL, FR))
    fmax = np.where(has_max, 0.5*x**3, np.maximum(FL, FR))
    flux = np.where(thL <= thR, fmin, fmax)
    has_fast = np.floor((hi + np.pi/4)/(np.pi/2))*(np.pi/2) - np.pi/4 >= lo
    speed = np.where(has_fast, 0.5*x, np.maximum(np.abs(0.5*x*np.sin(2*thL)), np.abs(0.5*x*np.sin(2*thR))))
    return flux, speed


def run_godunov(M, dx, R0fac=3.0, cfl=0.45, t_extra=None, label=""):
    rp, rm = horizons(M)
    X = 3*2*M + 6
    N = int(round(X/dx)); dx = X/N
    xe = np.linspace(0, X, N + 1); xc = 0.5*(xe[1:] + xe[:-1]); xi = xe[1:-1]
    R0 = R0fac*M
    m0 = np.where(xc < R0, M*(xc/R0)**3, M)
    B = xc**2*(-np.arcsin(np.sqrt(2*m0/xc**3)))
    q0 = R0**3/(2*M)
    t_b = math.sqrt((R0**3 - 2*M)/(4.5*M))           # analytic bounce time of the homogeneous ball
    t_hor = t_b - math.sqrt((rp**3 - 2*M)/(4.5*M))    # surface crosses r_+
    t_rh = 8*math.pi*M**2/3
    t_max = t_b + 1.6*t_rh + 50 if t_extra is None else t_b + t_extra
    t = 0.0; n = 0
    hist = []; t_trap_on = None; t_trap_off = None; t_disc = None
    next_out = 0.0
    while t < t_max:
        thL = recon(B[:-1], xc[:-1], xi); thR = recon(B[1:], xc[1:], xi)
        Fi, sp_ = godunov_flux(thL, thR, xi)
        Fall = np.concatenate([[0.0], Fi, [M]])
        smax = max(sp_.max(), np.abs(0.5*xc*np.sin(2*B/xc**2)).max(), 1e-3)
        dt = cfl*dx/smax
        if t + dt > t_max:
            dt = t_max - t
        B = B - dt/dx*(Fall[1:] - Fall[:-1])
        t += dt; n += 1
        if t >= next_out or t >= t_max:
            th = B/xc**2
            v = 0.5*xc*np.sin(2*th)
            m = F(th, xc)
            trapped = bool(np.any(v < -1))
            if trapped and t_trap_on is None:
                t_trap_on = t
            if t_trap_on is not None and not trapped and t_trap_off is None and t > t_b:
                t_trap_off = t
            # discontinuity diagnostics: jump of theta between neighbours outside the dust ball's smooth part
            dth = np.abs(np.diff(th))
            j = int(np.argmax(dth))
            # shell position: where m crosses M/2 (all mass in a thin shell after the bounce)
            k = int(np.argmax(m > 0.5*M))
            k99 = int(np.argmax(m > 0.99*M))
            k01 = int(np.argmax(m > 0.01*M))
            inner = th[: max(k01 - 2, 1)]
            hist.append({"t": t, "t_minus_tb": t - t_b, "max_dtheta": float(dth[j]), "x_maxjump": float(xi[j]),
                         "x_m50": float(xc[k]), "shell_width_1_99": float(xc[k99] - xc[k01]),
                         "trapped": trapped, "theta_inner_min_over_pi": float(inner.min()/np.pi) if inner.size else None,
                         "mass_total": float(np.sum(B)*0 + m[-1])})
            if t_disc is None and t > t_b and dth[j] > 0.5:
                t_disc = t
            next_out += max(0.002*t_max, 0.05)
        if t_trap_off is not None and t > t_trap_off + 5:
            break
    out = {"label": label, "M_ell": M, "dx": dx, "N": N, "steps": n, "q0": q0, "r_plus": rp, "r_minus": rm,
           "t_bounce": t_b, "t_horizon_analytic": t_hor, "t_trapped_first": t_trap_on,
           "t_trapped_gone": t_trap_off, "t_disc_theta_jump_gt_0.5": t_disc,
           "lifetime_ell": (t_trap_off - t_trap_on) if (t_trap_off and t_trap_on) else None,
           "lifetime_over_8piM2_3": ((t_trap_off - t_trap_on)/t_rh) if (t_trap_off and t_trap_on) else None,
           "history_sample": hist[:: max(1, len(hist)//40)]}
    return out


# ---------------------------------------------------------------- Part C: RH path + Oleinik check
def rh_path(M, check_every=20):
    rp, rm = horizons(M)
    Rb = (2*M)**(1/3)

    def states(tau, x):
        r = 1/(1 + 2.25*tau**2)                    # rho/rho_c of the homogeneous dust
        mL = min(0.5*r*x**3, M)
        thL = -np.pi + np.arcsin(math.sqrt(min(2*mL/x**3, 1.0)))
        thR = -np.arcsin(math.sqrt(min(2*M/x**3, 1.0)))
        return mL, thL, thR

    def rhs(tau, y):
        x = y[0]
        mL, thL, thR = states(tau, x)
        return [(M - mL)/(x**2*(thR - thL))]

    # start just after the bounce: small-tau series x_s ~ Rb + c tau^2 -> start with numerical small step
    tau0 = 1e-4; x0 = Rb*(1 + 1e-8)
    ev = lambda tau, y: y[0] - rp
    ev.terminal = True
    sol = solve_ivp(rhs, [tau0, 50*M**2 + 100], [x0], events=ev, rtol=1e-10, atol=1e-12, dense_output=True,
                    max_step=max(0.05, M**2/200))
    T_cross = sol.t_events[0][0] if len(sol.t_events[0]) else None
    t_hor_before_bounce = math.sqrt((rp**3 - 2*M)/(4.5*M))
    # Oleinik check along path: for u_L < u_R the flux graph must lie above the chord on (u_L, u_R)
    viol = []
    taus = np.linspace(tau0, sol.t[-1], 400)
    for tau in taus:
        x = float(sol.sol(tau)[0])
        mL, thL, thR = states(tau, x)
        s = (M - mL)/(x**2*(thR - thL))
        th = np.linspace(thL, thR, 2001)[1:-1]
        chord = mL + s*x**2*(th - thL)
        Fv = 0.5*x**3*np.sin(th)**2
        vL = 0.5*x*math.sin(2*thL); vR = 0.5*x*math.sin(2*thR)
        viol.append({"tau": float(tau), "x": x, "mL_over_M": mL/M, "s": s, "v_L": vL, "v_R": vR,
                     "lax_ok": bool(vL > s > vR), "oleinik_ok": bool(np.all(Fv >= chord - 1e-12*M))})
    first_bad = next((v for v in viol if not v["oleinik_ok"]), None)
    return {"M_ell": M, "r_plus": rp, "r_minus": rm, "R_b": Rb,
            "tau_shock_reaches_r_plus": T_cross,
            "lifetime_ell": (T_cross + t_hor_before_bounce) if T_cross else None,
            "lifetime_over_8piM2_3": ((T_cross + t_hor_before_bounce)/(8*math.pi*M**2/3)) if T_cross else None,
            "lifetime_s": ((T_cross + t_hor_before_bounce)*ELL_C_S) if T_cross else None,
            "first_admissibility_failure": first_bad,
            "fraction_of_path_oleinik_ok": float(np.mean([v["oleinik_ok"] for v in viol])),
            "fraction_of_path_lax_ok": float(np.mean([v["lax_ok"] for v in viol]))}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_path = HERE/"d2_dynamics_results.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res["units"] = {"ell_km": ELL_KM, "ell_over_c_s": ELL_C_S, "M_ell": MS}
    if which in ("all", "A"):
        res["A_analytic_shells"] = part_A()
    if which in ("all", "C"):
        res["C_rankine_hugoniot"] = {k: rh_path(M) for k, M in MS.items()}
    if which in ("all", "B"):
        runs = []
        for key, dxs in (("3", (0.02, 0.01, 0.005)), ("10", (0.04, 0.02))):
            for dx in dxs:
                t0 = time.time()
                r = run_godunov(MS[key], dx, label=f"{key}Msun_dx{dx}")
                r["wall_s"] = time.time() - t0
                print(key, dx, {k: r[k] for k in ("t_bounce", "t_trapped_first", "t_trapped_gone", "t_disc_theta_jump_gt_0.5", "lifetime_ell", "lifetime_over_8piM2_3", "wall_s")}, flush=True)
                runs.append(r)
        res["B_godunov"] = runs
    out_path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "B_godunov"}, indent=1, default=float)[:12000])


if __name__ == "__main__":
    main()
