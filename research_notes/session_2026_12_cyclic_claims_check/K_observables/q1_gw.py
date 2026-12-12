#!/usr/bin/env python3
"""Q1: present-day gravitational-wave spectrum from a bounce followed by kination.
Units: reduced Planck mass M_Pl = 1 in the mode calculation, rho_c = 1 (so time unit = 1/sqrt(rho_c)); GeV for the transfer to today.
Background law (LQC type, as quoted): 3 H^2 = rho (1 - rho/rho_c).  Tensor modes obey the GR equation (the cuscuton adds no tensor term):
   v'' + (k^2 - a''/a) v = 0, v = a h M_Pl/2 per polarisation, prime = conformal time.
Variant A (minimal): stiff fluid w = 1 on both sides: a^6 = 1 + 3 t^2 (a_b = 1), exact.
Variant B: canonical scalar with V = -V0 exp(-c phi) S(phi) (ekpyrotic, c = 10, eps = 50) that switches off before the bounce
           at a chosen rho_end/rho_c; standard Klein-Gordon equation, H from the LQC law, Hdot = -(rho+p)(1 - 2 rho/rho_c)/2.
Vacuum: adiabatic (Bunch-Davies) at early times when k^2 >> |a''/a|.  Out state: plane waves deep inside the horizon in the expanding kination.
n_k = |beta_k|^2;  d rho_GW / d ln k = k^4 n_k / (pi^2 a^4)  (two polarisations).
"""
import json, math
import numpy as np
from scipy.integrate import solve_ivp

M_PL = 2.435e18          # GeV
GEV_HZ = 1.519267e24     # 1 GeV/hbar in s^-1
T0 = 2.7255 * 8.617333e-14   # GeV
OMEGA_GAMMA_H2 = 2.473e-5
G_REH, GS_REH, GS0 = 106.75, 106.75, 3.909


# ---------- variant A: analytic stiff background ----------
def bgA(t):
    x = 1 + 3*t*t
    a = x**(1/6)
    H = t/x
    # a''/a in conformal time = a^2 (Hdot + 2 H^2);  Hdot = (1 - 3 t^2)/x^2
    Hd = (1 - 3*t*t)/x**2
    return a, H, a*a*(Hd + 2*H*H)


def run_mode_A(k, rtol=1e-10):
    # start: k^2 >> |a''/a| and k|tau| >> 1.  For stiff fluid a''/a = -1/(4 tau^2) far from the bounce: start at k|tau| = 200
    # cosmic time integration: v_tt + H v_t + (k^2/a^2 - (Hdot + 2H^2)) v = 0
    # tau = int dt/a ; far away a ~ (3 t^2)^(1/6): tau ~ (3/2) 3^(-1/6) |t|^(2/3) sign(t)
    tau_far = max(200.0/k, 30.0)
    t0 = -((tau_far*2/3)*3**(1/6))**1.5

    def rhs(t, y):
        a, H, app = bgA(t)
        vr, vi, pr, pi_ = y
        w2 = k*k/(a*a) - app/(a*a)
        return [pr, pi_, -H*pr - w2*vr, -H*pi_ - w2*vi]
    a0, H0, app0 = bgA(t0)
    # WKB initial condition with omega^2 = k^2 - a''/a (conformal), v = exp(-i int omega dtau)/sqrt(2 omega); v_t = v_tau/a
    om = math.sqrt(k*k - app0)
    y0 = [1/math.sqrt(2*om), 0.0, 0.0, -om/math.sqrt(2*om)/a0]
    t1 = -t0
    s = solve_ivp(rhs, (t0, t1), y0, method='DOP853', rtol=rtol, atol=1e-14)
    a1, H1, app1 = bgA(t1)
    v = s.y[0, -1] + 1j*s.y[1, -1]
    vp = (s.y[2, -1] + 1j*s.y[3, -1])*a1      # conformal derivative
    om1 = math.sqrt(k*k - app1)
    # n = (|v'|^2 + om^2 |v|^2)/(2 om) - 1/2
    n = (abs(vp)**2 + om1*om1*abs(v)**2)/(2*om1) - 0.5
    return n


# ---------- variant B: scalar with ekpyrotic exponential switched off before the bounce ----------
def make_B(c, rho_end):
    """potential V = -V0 exp(-c phi) / (1 + exp(-2c (phi - phi_e))); the scaling solution a ~ (-t)^p, p = 2/c^2, has
    rho = 3 p^2/t^2 (GR regime).  phi_e is chosen so that rho = rho_end when phi = phi_e on the scaling solution."""
    p = 2/c**2
    t_end = -math.sqrt(3*p*p/rho_end)
    phi_e = 0.0
    V0 = p*(1 - 3*p)/t_end**2      # V = -p(1-3p)/t^2 on the scaling solution, phi = phi_e + (2/c) ln(t/t_end)
    lam = 2*c

    def V(ph):
        u = ph - phi_e
        S = 1/(1 + np.exp(-lam*u)) if u > -700/lam else 0.0
        E = -V0*np.exp(-c*u) if u > -700/c else 0.0
        if S == 0.0:
            return 0.0, 0.0, 0.0
        V_ = E*S
        Vp = E*S*(-c + lam*(1 - S))
        Vpp = E*S*((-c + lam*(1 - S))**2 - lam*lam*S*(1 - S))
        return V_, Vp, Vpp
    return p, t_end, V0, V


def run_mode_B(k_list, c=10.0, rho_end=1e-3, rtol=1e-10):
    """Three segments: contraction with H = -sqrt(rho(1-rho)/3) until rho = 0.5, bounce with H integrated from
    Hdot = -(rho+p)(1-2rho)/2 until rho = 0.5 again, expansion with H = +sqrt(...). This keeps the constraint exact far from the bounce."""
    p, t_end, V0, V = make_B(c, rho_end)

    def rhs(t, y, k, mode):
        ph, pd, lna, H = y[:4]
        V_, Vp, _ = V(ph)
        rho = 0.5*pd*pd + V_
        Hd = -0.5*pd*pd*(1 - 2*rho)
        if mode != 0:
            H = mode*math.sqrt(max(rho*(1 - rho)/3, 0.0))
        out = [pd, -3*H*pd - Vp, H, Hd if mode == 0 else 0.0]
        if k is not None:
            a = math.exp(lna)
            vr, vi, pr, pi_ = y[4:]
            w2 = k*k/(a*a) - (Hd + 2*H*H)
            out += [pr, pi_, -H*pr - w2*vr, -H*pi_ - w2*vi]
        return out

    def rho_of(y):
        return 0.5*y[1]**2 + V(y[0])[0]

    def evolve(y0, t0, t1, k):
        """from the contraction (rho < 0.5) to time t1 after the bounce; returns state, time of bounce, lna at bounce"""
        ev_up = lambda t, y, k_, m: rho_of(y) - 0.5
        ev_up.terminal = True; ev_up.direction = 1
        s1 = solve_ivp(rhs, (t0, 1e12), y0, args=(k, -1), method='DOP853', rtol=rtol, atol=1e-14, events=ev_up)
        assert s1.status == 1, 'contraction did not reach rho = 0.5'
        y = s1.y[:, -1].copy(); y[3] = -math.sqrt(rho_of(y)*(1 - rho_of(y))/3)
        ev_b = lambda t, y, k_, m: y[3]
        ev_b.direction = 1
        ev_dn = lambda t, y, k_, m: rho_of(y) - 0.5
        ev_dn.terminal = True; ev_dn.direction = -1
        s2 = solve_ivp(rhs, (s1.t[-1], 1e12), y, args=(k, 0), method='DOP853', rtol=rtol, atol=1e-14, events=[ev_b, ev_dn])
        assert s2.status == 1, 'bounce segment did not end'
        t_b = float(s2.t_events[0][0]); yb = s2.y_events[0][0]
        y = s2.y[:, -1].copy()
        if t1 is None:
            return y, s2.t[-1], t_b, yb
        s3 = solve_ivp(rhs, (s2.t[-1], t1(t_b)), y, args=(k, 1), method='DOP853', rtol=rtol, atol=1e-14)
        return s3.y[:, -1], s3.t[-1], t_b, yb

    res = []; info = None
    for k in k_list:
        t_s = -max(300*abs(t_end), 250.0/k)
        ph_s = (2/c)*math.log(t_s/t_end); pd_s = 2/(c*t_s)
        rho_s = 0.5*pd_s**2 + V(ph_s)[0]
        H_s = -math.sqrt(rho_s*(1 - rho_s)/3)
        # background pass to normalise a_b = 1
        y, t_, t_b, yb = evolve([ph_s, pd_s, 0.0, H_s], t_s, None, None)
        lna_b = yb[2]
        if info is None:
            info = dict(c=c, rho_end=rho_end, t_end=t_end, t_bounce=t_b, rho_at_bounce=float(rho_of(yb)),
                        V_over_rho_at_bounce=float(V(yb[0])[0]/rho_of(yb)))
        a_s = math.exp(-lna_b)
        Hd = -0.5*pd_s**2*(1 - 2*rho_s)
        app = a_s*a_s*(Hd + 2*H_s**2)
        om = math.sqrt(k*k - app)
        y0 = [ph_s, pd_s, -lna_b, H_s, 1/math.sqrt(2*om), 0.0, 0.0, -om/math.sqrt(2*om)/a_s]
        kt_start = k*(-t_s)/(a_s*(1 - p))
        tau_far = max(200.0/k, 30.0)
        y, t1, t_b, yb = evolve(y0, t_s, lambda tb: tb + ((tau_far*2/3)*3**(1/6))**1.5, k)
        a1 = math.exp(y[2])
        rho = rho_of(y)
        H1 = math.sqrt(rho*(1 - rho)/3)
        Hd = -0.5*y[1]**2*(1 - 2*rho)
        app1 = a1*a1*(Hd + 2*H1**2)
        v = y[4] + 1j*y[5]; vp = (y[6] + 1j*y[7])*a1
        om1 = math.sqrt(k*k - app1)
        n = (abs(vp)**2 + om1*om1*abs(v)**2)/(2*om1) - 0.5
        res.append(dict(k=float(k), n=float(n), k_tau_start=float(kt_start), rho_a6_late=float(rho*a1**6)))
    return info, res


def transfer(E_b, T_reh, kappa, n, rho_a6=1.0):
    """kappa = k/(a_b sqrt(rho_c)) [M_Pl = 1]; after the bounce rho = rho_a6 * rho_c (a_b/a)^6 (rho_a6 = 1 for variant A).
    Returns f today [Hz] and Omega_GW h^2 per ln k."""
    rho_c = E_b**4                                    # GeV^4
    rho_reh = (math.pi**2/30)*G_REH*T_reh**4
    ab_over_areh = (rho_reh/(rho_a6*rho_c))**(1/6)
    areh_over_a0 = (GS0/GS_REH)**(1/3)*T0/T_reh
    k_phys_b = kappa*math.sqrt(rho_c)/M_PL            # GeV, physical wavenumber at a = a_b
    f0 = k_phys_b*ab_over_areh*areh_over_a0*GEV_HZ/(2*math.pi)
    # Omega_GW at reheating: k^4 n /(pi^2 a_reh^4 rho_reh)
    om_reh = (k_phys_b*ab_over_areh)**4*n/(math.pi**2*rho_reh)
    fac_today = OMEGA_GAMMA_H2*(G_REH/2)*(GS0/GS_REH)**(4/3)
    return f0, om_reh*fac_today, dict(N_kin=float(-math.log(ab_over_areh)), fac_today=fac_today, rho_reh=rho_reh)


if __name__ == '__main__':
    out = {}
    E_b, T_reh = 3.2e16, 1e12
    H_b = E_b**2/(math.sqrt(12)*M_PL)
    out['H_b_GeV'] = H_b
    out['H_b_over_M_Pl'] = H_b/M_PL
    # (a) simple redshift estimates
    rho_c = E_b**4
    rho_reh = (math.pi**2/30)*G_REH*T_reh**4
    areh_over_a0 = (GS0/GS_REH)**(1/3)*T0/T_reh
    est = {}
    for name, rho_start, a_fac in (('k = a H at H_max (rho = rho_c/2, a = 2^(1/6) a_b)', rho_c/2, 1.0), ):
        # at H_max: a_Hmax/a_reh = (rho_reh/(rho_c/2))^(1/6)
        r = (rho_reh/rho_start)**(1/6)
        est['f = H_b/(2 pi) redshifted from a(H_max), rho = rho_c/2 there'] = H_b/(2*math.pi)*r*areh_over_a0*GEV_HZ
    r = (rho_reh/(rho_c/4))**(1/6)
    est['f = H_b/(2 pi) redshifted as if kination started at rho = 3 H_b^2 M_Pl^2 = rho_c/4 (GR relation)'] = H_b/(2*math.pi)*r*areh_over_a0*GEV_HZ
    est['N_kin for rho from rho_c/4 to rho_reh'] = -math.log(r)
    r = (rho_reh/rho_c)**(1/6)
    est['f = H_b/(2 pi) redshifted from a_b (rho = rho_c)'] = H_b/(2*math.pi)*r*areh_over_a0*GEV_HZ
    est['N_kin for rho from rho_c to rho_reh'] = -math.log(r)
    out['simple_estimates_Hz'] = est
    # amplitude estimate with a flat-like amplitude P_t = 2 H_b^2/(pi^2 M_Pl^2) at the peak (assumption stated in the task)
    P_t = 2*H_b**2/(math.pi**2*M_PL**2)
    r4 = (rho_c/4/rho_reh)**(1/3)     # (a_reh/a_start)^2 = k_b/k_reh
    fac_today = OMEGA_GAMMA_H2*(G_REH/2)*(GS0/GS_REH)**(4/3)
    out['amplitude_estimates'] = {
        'P_t(k_b) = 2 H_b^2/(pi^2 M_Pl^2)': P_t,
        'fac_today = Omega_gamma h^2 (g*/2)(g_s0/g_s)^(4/3)': fac_today,
        'k_b/k_reh = (a_reh/a_start)^2 with rho_start = rho_c/4': r4,
        'Omega_GW h^2 = fac * P_t/24 * (k_b/k_reh)': fac_today*P_t/24*r4,
        'Omega_GW h^2 = fac * P_t/12 * (k_b/k_reh)': fac_today*P_t/12*r4,
        'quoted': 2.23e-11,
        'quoted / (fac * P_t * k_b/k_reh)': 2.23e-11/(fac_today*P_t*r4),
    }

    # (b) numerical Bogoliubov spectrum, variant A
    ks = np.logspace(-2, math.log10(6.0), 40)
    specA = []
    for k in ks:
        n = run_mode_A(k)
        f0, om, info = transfer(E_b, T_reh, k, n)
        specA.append(dict(kappa=float(k), n=float(n), k4n=float(k**4*n), f_Hz=f0, Omega_GW_h2=om))
        print('A k=%.4f n=%.4e k^4 n=%.4e f=%.3e Hz Om h2=%.3e' % (k, n, k**4*n, f0, om), flush=True)
    out['transfer_info'] = info
    # convergence in tolerance and start distance for three k
    conv = []
    for k in (0.1, 0.5, 2.0):
        conv.append({'k': k, 'n_rtol1e-10': run_mode_A(k, 1e-10), 'n_rtol1e-12': run_mode_A(k, 1e-12)})
    out['variantA_convergence'] = conv
    out['variantA_spectrum'] = specA

    def summarize(spec):
        om = np.array([s['Omega_GW_h2'] for s in spec]); f = np.array([s['f_Hz'] for s in spec])
        i = int(np.argmax(om))
        # refine the peak with a parabola in log-log
        if 0 < i < len(om) - 1:
            x = np.log(f[i-1:i+2]); y = np.log(om[i-1:i+2])
            cpar = np.polyfit(x, y, 2)
            xp = -cpar[1]/(2*cpar[0]); fpk = math.exp(xp); ompk = math.exp(np.polyval(cpar, xp))
        else:
            fpk, ompk = f[i], om[i]
        integ = float(np.sum(0.5*(om[1:] + om[:-1])*np.diff(np.log(f))))
        lo = spec[0]; 
        slope_low = float(np.polyfit(np.log(f[:8]), np.log(np.clip(om[:8], 1e-300, None)), 1)[0])
        return dict(f_peak_Hz=float(fpk), Omega_GW_h2_peak=float(ompk), integral_dlnf=integ, integral_over_peak=integ/float(ompk),
                    kappa_peak=float(spec[i]['kappa']), n_at_peak=float(spec[i]['n']), low_k_slope_dlnOmega_dlnf=slope_low)
    out['variantA_summary'] = summarize(specA)
    print(json.dumps(out['variantA_summary'], indent=1))

    # variant B
    out['variantB'] = {}
    ksB = np.logspace(-2, math.log10(6.0), 28)
    for rho_end in (1e-3, 1e-1, 0.5):
        info, res = run_mode_B(ksB, c=10.0, rho_end=rho_end)
        spec = []
        for r in res:
            f0, om, _ = transfer(E_b, T_reh, r['k'], r['n'], rho_a6=r['rho_a6_late'])
            spec.append(dict(kappa=r['k'], n=r['n'], f_Hz=f0, Omega_GW_h2=om, k_tau_start=r['k_tau_start'], rho_a6_late=r['rho_a6_late']))
            print('B rho_end=%g k=%.4f n=%.4e f=%.3e Om=%.3e ktau0=%.1f rho a^6=%.4f' % (rho_end, r['k'], r['n'], f0, om, r['k_tau_start'], r['rho_a6_late']), flush=True)
        out['variantB']['rho_end=%g' % rho_end] = dict(info=info, spectrum=spec, summary=summarize(spec))
        print(json.dumps(out['variantB']['rho_end=%g' % rho_end]['summary'], indent=1))
    json.dump(out, open('q1_gw.json', 'w'), indent=1)
