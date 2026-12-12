# Verifier, Q1: tensor spectrum through an LQC-law bounce into kination.
# Own route: cosmic time, variable mu = a h, Bogoliubov beta by Wronskian projection on exact
# Hankel solutions of the kination asymptotics (eta_eff = 1/(2 a H)); adiabatic estimator as cross-check.
# Units: M_Pl = 1 (reduced), rho_c = 1, a_b = 1.  k is in units a_b sqrt(rho_c)/M_Pl.
import json, numpy as np
from scipy.integrate import solve_ivp
from scipy.special import hankel1, hankel2
from scipy.interpolate import CubicSpline

MPL = 2.435e18; T0 = 2.7255*8.617333e-14; OGH2 = 2.473e-5; GR = 106.75; GS0 = 3.909; HZ = 1.519267e24
PI = np.pi

def u_out(k, eta):   # positive-frequency kination mode in expansion (eta > 0), and d/deta
    z = k*eta
    u = np.sqrt(PI/(4*k))*np.sqrt(z)*hankel2(0, z)
    du = k*np.sqrt(PI/(4*k))*(hankel2(0, z)/(2*np.sqrt(z)) - np.sqrt(z)*hankel2(1, z))
    return u, du

def u_in(k, eta_abs):  # positive-frequency mode in contraction, eta = -eta_abs; returns mu, dmu/deta
    z = k*eta_abs
    u = np.sqrt(PI/(4*k))*np.sqrt(z)*hankel1(0, z)
    du_dabs = k*np.sqrt(PI/(4*k))*(hankel1(0, z)/(2*np.sqrt(z)) - np.sqrt(z)*hankel1(1, z))
    return u, -du_dabs

# ---------- Route A: stiff fluid both sides, analytic background ----------
def bgA(t):
    s = 1 + 3*t*t
    a = s**(1/6); H = t/s; Hd = (1 - 3*t*t)/s**2
    return a, H, Hd

def rhsA(t, y, k):
    a, H, Hd = bgA(t)
    mu = y[0] + 1j*y[1]; p = y[2] + 1j*y[3]
    dmu = p/a; dp = -(k*k - a*a*(Hd + 2*H*H))*mu/a
    return [dmu.real, dmu.imag, dp.real, dp.imag]

def t_of_keta(k, keta):   # kination asymptotics: eta = 3^(-1/6) * 1.5 * |t|^(2/3)
    eta = keta/k
    return (eta/(1.5*3**(-1/6)))**1.5

def modeA(k, keta0=400.0, rtol=1e-11):
    ti = -max(t_of_keta(k, keta0), 200.0)
    a, H, Hd = bgA(ti); eta_abs = 1/(2*a*abs(H))
    mu, dmu = u_in(k, eta_abs)
    tf = -ti
    sol = solve_ivp(rhsA, [ti, tf], [mu.real, mu.imag, dmu.real, dmu.imag], args=(k,), method='DOP853', rtol=rtol, atol=1e-30)
    y = sol.y[:, -1]; mu = y[0] + 1j*y[1]; p = y[2] + 1j*y[3]
    a, H, Hd = bgA(tf); eta = 1/(2*a*H)
    u, du = u_out(k, eta)
    beta = -1j*(u*p - du*mu)
    alpha = 1j*(np.conj(u)*p - np.conj(du)*mu)
    n_h = abs(beta)**2
    n_ad = (abs(p)**2 + k*k*abs(mu)**2)/(2*k) - 0.5
    return n_h, n_ad, abs(alpha)**2 - abs(beta)**2

# ---------- Route B: scalar field with own ekpyrotic well in the LQC law ----------
def Vfun(phi, V0, c, q):
    L = np.logaddexp(c*phi, -q*phi)
    V = -V0*np.exp(-L)
    Lp = c*np.exp(c*phi - L) - q*np.exp(-q*phi - L)
    return V, -V*Lp

def rhsB_bg(t, y, V0, c, q):
    phi, v, H, lna = y
    V, Vp = Vfun(phi, V0, c, q)
    rho = 0.5*v*v + V
    return [v, -3*H*v - Vp, -0.5*v*v*(1 - 2*rho), H]

def rhsB(t, y, k, V0, c, q):
    phi, v, H, lna = y[:4]
    V, Vp = Vfun(phi, V0, c, q)
    rho = 0.5*v*v + V
    Hd = -0.5*v*v*(1 - 2*rho)
    a = np.exp(lna)
    mu = y[4] + 1j*y[5]; p = y[6] + 1j*y[7]
    dmu = p/a; dp = -(k*k - a*a*(Hd + 2*H*H))*mu/a
    return [v, -3*H*v - Vp, Hd, H, dmu.real, dmu.imag, dp.real, dp.imag]

def rhsB2(t, y, k, V0, c, q):
    # post-bounce stage: H from the constraint 3H^2 = rho(1 - rho) (no drift of the constraint)
    phi, v, _, lna = y[:4]
    V, Vp = Vfun(phi, V0, c, q)
    rho = 0.5*v*v + V
    H = np.sqrt(max(rho*(1 - rho), 0.0)/3)
    Hd = -0.5*v*v*(1 - 2*rho)
    a = np.exp(lna)
    mu = y[4] + 1j*y[5]; p = y[6] + 1j*y[7]
    dmu = p/a; dp = -(k*k - a*a*(Hd + 2*H*H))*mu/a
    return [v, -3*H*v - Vp, Hd, H, dmu.real, dmu.imag, dp.real, dp.imag]

def backgroundB(eps, q, depth, Hi=-2e-7):
    """Start on the ekpyrotic scaling solution with H = Hi; depth = |V_min|/rho_c (V0 calibrated numerically)."""
    c = np.sqrt(2*eps)
    ph = np.linspace(-5, 5, 200001)
    V0 = depth/np.max(-Vfun(ph, 1.0, c, q)[0])
    t = 1/(eps*Hi)                    # H = 1/(eps t)
    v = 2/(c*t)
    A2 = V0*c**4/(2*(c*c - 6))        # V0/A^2 = 2(c^2-6)/c^4
    phi = (2/c)*np.log(np.sqrt(A2)*(-t))
    y0 = [phi, v, Hi, 0.0]
    V, _ = Vfun(phi, V0, c, q); rho = 0.5*v*v + V
    c0 = (3*Hi*Hi - rho*(1 - rho))/(3*Hi*Hi)
    ev = lambda tt, y, *a: y[2]
    ev.terminal = True; ev.direction = 1
    sol = solve_ivp(rhsB_bg, [t, t + 1e13], y0, args=(V0, c, q), method='DOP853', rtol=1e-12, atol=1e-30, dense_output=True, events=ev)
    tb = sol.t[-1]; yb = sol.y[:, -1]
    ts = t + (tb - t)*(1 - np.exp(-np.linspace(0, 30, 200001)))   # dense near the bounce
    Y = sol.sol(ts)
    return dict(c=c, q=q, V0=V0, eps=eps, depth=depth, t0=t, y0=y0, c0=c0, tb=tb, yb=yb.tolist(), ts=ts, Y=Y)

def modeB(k, B, ratio0=1500.0, keta1=300.0, rtol=1e-11):
    V0, c, q = B['V0'], B['c'], B['q']
    ts, Y = B['ts'], B['Y']
    lna_b = B['yb'][3]
    kk = k*np.exp(lna_b)              # k given in units of a_b sqrt(rho_c)
    r = kk/(np.exp(Y[3])*np.abs(Y[2]) + 1e-300)
    idx = np.where(r[:-5] < ratio0)[0]
    i0 = max(idx[0] - 1, 0) if len(idx) else len(ts) - 6
    if i0 == 0 and r[0] < 200: return None
    y0 = Y[:, i0]
    mu = 1/np.sqrt(2*kk); p = -1j*kk*mu
    y0 = list(y0) + [mu.real, mu.imag, p.real, p.imag]
    # stage 1: to the bounce and 2 time units beyond (H > 0, rho < rho_c/2 by then)
    s1 = solve_ivp(rhsB, [ts[i0], B['tb'] + 2.0], y0, args=(kk, V0, c, q), method='DOP853', rtol=rtol, atol=1e-30)
    # stage 2: geometric chunks in (t - t_b) until k eta >= keta1 and rho < 1e-3 (no root finding needed)
    tcur = s1.t[-1]; ycur = s1.y[:, -1]
    for _ in range(200):
        Vf, _v = Vfun(ycur[0], V0, c, q); rho = 0.5*ycur[1]**2 + Vf
        if kk/(np.exp(ycur[3])*ycur[2]) >= 2*keta1 and rho < 1e-3: break
        tnext = B['tb'] + 1.5*(tcur - B['tb'])
        s = solve_ivp(rhsB2, [tcur, tnext], ycur, args=(kk, V0, c, q), method='DOP853', rtol=rtol, atol=1e-30)
        tcur = s.t[-1]; ycur = s.y[:, -1]
        Vf, _v = Vfun(ycur[0], V0, c, q); rho = 0.5*ycur[1]**2 + Vf
        ycur[2] = np.sqrt(rho*(1 - rho)/3)
    y = ycur; mu = y[4] + 1j*y[5]; p = y[6] + 1j*y[7]
    a = np.exp(y[3]); H = y[2]; eta = 1/(2*a*H)
    u, du = u_out(kk, eta)
    beta = -1j*(u*p - du*mu)
    n_ad = (abs(p)**2 + kk*kk*abs(mu)**2)/(2*kk) - 0.5
    Vf, _ = Vfun(y[0], V0, c, q); rho = 0.5*y[1]**2 + Vf
    ab_eff = a*rho**(1/6)             # asymptotic kination: rho = rho_c (a_b_eff/a)^6
    return abs(beta)**2, n_ad, ab_eff/np.exp(lna_b), r[i0]

# ---------- transfer to today ----------
def today(kt, nk, Eb=3.2e16, Treh=1e12, ab_eff=1.0):
    """kt: k/(a_b sqrt(rho_c)/M_Pl); returns f [Hz], Omega_GW h^2 per ln k."""
    rc = Eb**4; rreh = (PI**2/30)*GR*Treh**4
    a_reh = ab_eff*(rc/rreh)**(1/6)                      # a_b = 1
    a0 = a_reh*(GR/GS0)**(1/3)*Treh/T0
    kphys = kt*np.sqrt(rc)/MPL                           # GeV, at a = 1
    f = kphys/(2*PI*a0)*HZ
    Om_reh = kphys**4*nk/(PI**2*a_reh**4*rreh)
    Om0 = OGH2*(GR/2)*(GS0/GR)**(4/3)*Om_reh
    return f, Om0

def summarize(kt, nk, label, ab_eff=1.0, Eb=3.2e16, Treh=1e12):
    f, Om = today(kt, nk, Eb, Treh, ab_eff)
    ok = nk > 1e-9          # below this the Bogoliubov number is at the integration noise level
    cs = CubicSpline(np.log(kt[ok]), np.log(Om[ok]))
    lf = np.linspace(np.log(kt[ok][0]), np.log(kt[ok][-1]), 20001)
    Of = np.exp(cs(lf)); i = Of.argmax()
    integ = np.trapezoid(Of, lf)
    ff, _ = today(np.exp(lf), 1.0, Eb, Treh, ab_eff)
    bbn = 5.62e-6*0.30
    Tmin = Treh*(integ/bbn)**0.75
    f518 = np.exp(np.interp(np.log(5.18e9), np.log(ff), np.log(Of)))
    Hb = np.sqrt(Eb**4/12)/MPL
    kpk = np.exp(lf[i])
    return dict(label=label, f_peak_GHz=ff[i]/1e9, Omh2_peak=Of[i], k_peak=kpk, peak_at_grid_edge=bool(i in (0, len(lf)-1)),
                kphys_over_Hb_at_bounce=kpk*np.sqrt(12.0)/ab_eff, integral_lnf=integ, T_reh_min_GeV=Tmin,
                Omh2_at_5p18GHz=f518, ratio_peak_to_quoted=Of[i]/2.23e-11, ratio_at_5p18_to_quoted=f518/2.23e-11,
                n_k_at_k_eq_aHb=float(np.exp(np.interp(np.log(12**-0.5*2**(1/6)*ab_eff), np.log(kt[ok]), np.log(nk[ok])))))

if __name__ == "__main__":
    out = {}
    Eb = 3.2e16; Treh = 1e12
    Hb = np.sqrt(Eb**4/12)/MPL
    rc = Eb**4; rreh = (PI**2/30)*GR*Treh**4
    a0_over_areh = (GR/GS0)**(1/3)*Treh/T0
    simple = {}
    for name, rstar in [("rho_c", 1.0), ("rho_c/2 (where |H| is maximal)", 0.5), ("rho_c/4 = 3 H_b^2 M_Pl^2 (GR Friedmann with H_b)", 0.25)]:
        simple[name] = Hb*HZ/(2*PI)/((rstar*rc/rreh)**(1/6)*a0_over_areh)/1e9
    out['constants'] = dict(H_b_GeV=Hb, rho_reh_GeV4=rreh, N_kin_from_rho_c=float(np.log((rc/rreh)**(1/6))), a0_over_areh=a0_over_areh,
                            transfer_factor=OGH2*(GR/2)*(GS0/GR)**(4/3), bbn_bound_integral=5.62e-6*0.3,
                            bbn_coefficient_own=(7/8)*(4/11)**(4/3)*OGH2)
    out['f_Hubble_scale_GHz'] = simple
    # reverse engineering of 2.23e-11 (stated as such)
    tf = OGH2*(GR/2)*(GS0/GR)**(4/3); hb2 = (Hb/MPL)**2
    cand = {}
    for rname, rstar in [("rho_c", 1.0), ("rho_c/2", 0.5), ("rho_c/4", 0.25)]:
        g = (rstar*rc/rreh)**(1/3)
        for cname, C in [("1/(6 pi^2)", 1/(6*PI**2)), ("1/(12 pi^2)", 1/(12*PI**2)), ("1/(24 pi^2)", 1/(24*PI**2)), ("1/(36 pi^2)", 1/(36*PI**2)), ("1/(48 pi^2)", 1/(48*PI**2)), ("1/(3 pi^2) * 1/12 * 1/... no", None)]:
            if C is None: continue
            cand[f"Omega = {cname} (H_b/M_Pl)^2, growth from {rname}"] = C*hb2*g*tf
    out['reverse_engineering_2p23e-11'] = {k: dict(value=v, ratio_to_quoted=v/2.23e-11) for k, v in cand.items()}
    out['required_C_for_quoted'] = {r: 2.23e-11/(hb2*(s*rc/rreh)**(1/3)*tf) for r, s in [("rho_c", 1.0), ("rho_c/2", 0.5), ("rho_c/4", 0.25)]}

    kt = np.exp(np.linspace(np.log(0.02), np.log(30), 44))
    # Route A
    resA = [modeA(k) for k in kt]
    nA = np.array([r[0] for r in resA]); nAad = np.array([r[1] for r in resA])
    out['routeA'] = dict(k=kt.tolist(), n_hankel=nA.tolist(), n_adiabatic=nAad.tolist(),
                         wronskian_defect_max=float(max(abs(r[2] - 1) for r in resA)),
                         max_rel_diff_estimators=float(np.max(np.abs(nA - nAad)/np.maximum(nA, 1e-12)*(nA > 1e-6))))
    # tolerance convergence on three modes
    out['routeA']['convergence'] = [dict(k=k, n_rtol_1em11=modeA(k)[0], n_rtol_1em9=modeA(k, rtol=1e-9)[0], n_keta800=modeA(k, keta0=800.)[0]) for k in (0.1, 1.0, 4.0)]
    out['routeA']['summary_Treh_1e12'] = summarize(kt, nA, "A stiff/stiff")
    out['routeA']['summary_Treh_1e10'] = summarize(kt, nA, "A stiff/stiff, T_reh = 1e10", Treh=1e10)
    out['routeA']['summary_Eb_2.25e16'] = summarize(kt, nA, "A stiff/stiff, E_b = 2.25e16", Eb=2.25e16)
    print(json.dumps(out['f_Hubble_scale_GHz'], indent=1)); print(json.dumps(out['routeA']['summary_Treh_1e12'], indent=1))
    # Route B
    out['routeB'] = []
    for eps, q, depth in [(18, 4, 1e-4), (18, 4, 1e-2), (50, 10, 1e-2), (50, 4, 0.3), (18, 10, 0.3)]:
        B = backgroundB(eps, q, depth)
        import time; _t = time.time()
        rows = []
        for k in kt:
            r = modeB(k, B)
            if r is not None: rows.append((k,) + r)
        rows = np.array(rows)
        # rescale k to units of the effective a_b of the asymptotic kination (so that transfer formulas apply)
        s = summarize(rows[:, 0], rows[:, 1], f"B eps={eps} q={q} depth={depth}", ab_eff=float(np.median(rows[:, 3])))
        s.update(constraint_initial=B['c0'], ab_eff_over_ab=float(np.median(rows[:, 3])), n_modes=len(rows), min_start_ratio=float(rows[:, 4].min()),
                 max_rel_diff_estimators=float(np.max(np.abs(rows[:, 1] - rows[:, 2])/np.maximum(rows[:, 1], 1e-12)*(rows[:, 1] > 1e-6))),
                 k=rows[:, 0].tolist(), n=rows[:, 1].tolist())
        out['routeB'].append(s)
        print(json.dumps({kk: vv for kk, vv in s.items() if kk not in ('k', 'n')}, indent=1))
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
