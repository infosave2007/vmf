#!/usr/bin/env python3
"""P6 / V2: graviton production through the LQC-type bounce followed by kination (own Bogoliubov calculation).
Tensor modes in cuscuton gravity obey the GR equation v'' + (k^2 - a''/a) v = 0 (the cuscuton has no tensor sector of its own).
Units: 8 pi G = 1, rho_c = 1, a = 1 at the bounce, k in units sqrt(rho_c)/M_Pl.
Two histories: (1) free field, w = 1 before and after the bounce; (2) ekpyrotic contraction in my logistic well (c_in = 8 and 10),
kinetic bounce, kination. Out state: exact kination modes sqrt(pi eta/4) H0^(2)(k eta), eta = 1/(2 a H)."""
import json, math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import hankel1, hankel2, h1vp, h2vp
from vhot import Pot

S3 = math.sqrt(3.0)
MPL = 2.435e18; EB = 3.2e16; T0 = 2.3487e-13; G = 106.75; GS0 = 3.909; GEV_HZ = 1.5193e24
OMR_H2 = 2.473e-5*(1 + 0.2271*3.046)                      # photons + 3 massless neutrinos (from memory)
TRANSFER = OMR_H2*(G/3.363)*(GS0/G)**(4.0/3.0)             # (rho_GW/rho_r at reheating) -> Omega_GW,0 h^2
RC = (EB/MPL)**4                                          # rho_c / M_Pl^4
BBN = 5.6e-6*0.3                                          # integral of Omega_GW h^2 dlnf < 5.6e-6 Delta N_eff (from memory), Delta N_eff < 0.3

def bg_rhs(t, y, pot):
    phi, v, th, lna = y[:4]
    Vp = pot.VVp(phi)[1] if pot is not None else 0.0
    H = math.sin(th)/(2*S3)
    return [v, -3*H*v - Vp, -S3*v*v, H]

def full_rhs(t, y, pot, k):
    phi, v, th, lna = y[:4]
    Vp = pot.VVp(phi)[1] if pot is not None else 0.0
    H = math.sin(th)/(2*S3)
    a = math.exp(lna)
    Hd = -0.5*math.cos(th)*v*v
    app = a*a*(2*H*H + Hd)
    w = k*k - app
    return [v, -3*H*v - Vp, -S3*v*v, H, y[6]/a, y[7]/a, -w*y[4]/a, -w*y[5]/a]

def kin_mode(k, eta):
    """u = sqrt(pi eta/4) H0^(2)(k eta) and du/deta (eta > 0), positive frequency in the kination era."""
    x = k*eta
    u = math.sqrt(math.pi*eta/4)*hankel2(0, x)
    du = 0.5*u/eta + math.sqrt(math.pi*eta/4)*k*h2vp(0, x)
    return u, du

def history(pot, kind, ks, c_in=None):
    # ---- initial background state in contraction
    if kind == 'free':
        E_i = None
    res = []
    # background-only pass to find ln a at the bounce and the kination constant C = K a^6
    def init(Ei_or_H):
        if kind == 'free':
            Ei = Ei_or_H
            th = -2*math.asin(math.sqrt(Ei)); v = math.sqrt(2*Ei); return [0.0, v, th, 0.0]
        Hi = Ei_or_H
        eps = 0.5*c_in**2
        Vabs = (eps - 3)*Hi**2
        x = math.log(Vabs/(2*pot.V0))/pot.c_in            # V = -2 V0 exp(c_in x), x = u - P < 0
        v = math.sqrt(2*eps)*Hi
        E = 3*Hi*Hi
        return [pot.P + x, v, -2*math.asin(math.sqrt(E)), 0.0]
    out = []
    for k in ks:
        if kind == 'free':
            # start where k |eta| = 40, |eta| = 1/(2 a |H|); for w = 1: a^6 = 1/E, H = -sqrt(E(1-E)/3)
            # solve for E_i by iteration
            Ei = 1e-6
            for _ in range(60):
                a = Ei**(-1/6.0); Hh = math.sqrt(Ei*(1 - Ei)/3)
                eta = 1/(2*a*Hh)
                Ei *= (k*eta/40.0)**1.5
                Ei = min(Ei, 1e-3)
            y0 = init(Ei); a_i = Ei**(-1/6.0); y0[3] = math.log(a_i)       # exact for the free field: a_b = 1
            Hh = math.sin(y0[2])/(2*S3); eta = 1/(2*a_i*abs(Hh))
            x = k*eta
            # in-mode: sqrt(pi |eta|/4) H0^(1)(k |eta|), d/d eta with eta = -|eta|
            u = math.sqrt(math.pi*eta/4)*hankel1(0, x)
            du_dabs = 0.5*u/eta + math.sqrt(math.pi*eta/4)*k*h1vp(0, x)
            vm, dvm = u, -du_dabs
            lna_shift = 0.0
        else:
            Hi = k/300.0        # in-vacuum error (eps-2) a^2 H^2/k^2 = 3e-4 (process note: first version used min(3e-6, k/1000); correct but too slow, stopped after 15 modes)
            y0 = init(Hi)
            # background-only pass for ln a at the bounce
            ev = lambda t, y, p: math.sin(y[2]) if y[2] < -1.0 else 1.0
            ev.terminal = True
            evb = lambda t, y, p: y[2] + math.pi
            evb.terminal = True                       # stop the background pass at the bounce (theta = -pi)
            b = solve_ivp(bg_rhs, (0, 1e12), y0, args=(pot,), method='DOP853', rtol=1e-11, atol=1e-18, events=[evb])
            lna_b = b.y_events[0][0][3]
            y0[3] = -lna_b
            a_i = math.exp(y0[3])
            vm = 1/math.sqrt(2*k); dvm = -1j*k*vm          # plane wave, eta = 0 at the start (phase irrelevant)
            lna_shift = 0.0
        Y0 = y0 + [vm.real, vm.imag, dvm.real, dvm.imag]
        # stop in kination when E < 1e-10 (LQC corrections and the potential are negligible there)
        def stop(t, y, p, kk):
            E = math.sin(0.5*y[2])**2
            return (E - 1e-10) if (math.sin(y[2]) > 0) else 1.0
        stop.terminal = True; stop.direction = -1
        s = solve_ivp(full_rhs, (0, 1e14), Y0, args=(pot, k), method='DOP853', rtol=1e-10, atol=1e-14, events=[stop])
        y = s.y[:, -1]
        a = math.exp(y[3]); H = math.sin(y[2])/(2*S3); K = 0.5*y[1]**2
        V = pot.VVp(y[0])[0] if pot is not None else 0.0
        C = K*a**6
        eta = 1/(2*a*H)
        u, du = kin_mode(k, eta)
        v_ = complex(y[4], y[5]); dv_ = complex(y[6], y[7])
        beta = -1j*(u*dv_ - du*v_)
        alpha = 1j*(np.conj(u)*dv_ - np.conj(du)*v_)
        out.append(dict(k=k, beta2=abs(beta)**2, unitarity=abs(alpha)**2 - abs(beta)**2 - 1, C=C, V_over_K_at_match=abs(V)/K, k4beta2=k**4*abs(beta)**2, status=s.status))
        print(kind, c_in, 'k %.4f |beta|^2 %.4e k^4|beta|^2 %.4e unit %.1e C %.4f' % (k, out[-1]['beta2'], out[-1]['k4beta2'], out[-1]['unitarity'], C), flush=True)
    return out

def observables(rows, label):
    ks = np.array([r['k'] for r in rows]); s = np.array([r['k4beta2'] for r in rows]); C = rows[-1]['C']
    ip = int(np.argmax(s))
    I = float(np.trapezoid(s, np.log(ks)))
    d = dict(label=label, C=C, k_peak=float(ks[ip]), peak_k4beta2=float(s[ip]), integral_dlnk=I, peak_at_grid_edge=bool(ip in (0, len(ks) - 1)))
    # slopes below the peak
    lo = (ks < 0.3*ks[ip]) & (s > 0)
    if lo.sum() > 3:
        d['IR_slope_dlnOmega_dlnk'] = float(np.polyfit(np.log(ks[lo]), np.log(s[lo]), 1)[0])
    rho_c = EB**4
    def at(T):
        rho_reh = math.pi**2/30*G*T**4
        R = (C**2*rho_reh/rho_c)**(1/3.0)               # comoving radiation, a_b = 1
        a_reh = math.sqrt(C/R)
        a0 = a_reh*(T/T0)*(G/GS0)**(1/3.0)
        f = ks[ip]*(EB**2/MPL)*GEV_HZ/(2*math.pi)/a0
        amp = s[ip]*RC/math.pi**2/R*TRANSFER
        integ = I*RC/math.pi**2/R*TRANSFER
        return dict(T_reh=T, N_kin_ideal=math.log(a_reh), f_peak_GHz=f/1e9, Omega_GW_h2_peak=amp, Omega_GW_h2_integral=integ, BBN_ratio=integ/BBN)
    d['at_T_reh_1e12'] = at(1e12); d['at_T_reh_2.2e8'] = at(2.2e8); d['at_T_reh_1.54e14'] = at(1.54e14)
    # lower limit on T_reh from the BBN integral: integral scales as T^(-4/3)
    d['T_reh_min_BBN_GeV'] = 1e12*(d['at_T_reh_1e12']['BBN_ratio'])**0.75
    d['T_reh_min_if_quoted_peak_equals_integral'] = 1e12*(2.23e-11/BBN)**0.75
    return d

if __name__ == '__main__':
    ks = np.exp(np.linspace(math.log(0.02), math.log(6.0), 36))
    out = dict(constants=dict(TRANSFER=TRANSFER, RC=RC, BBN_limit=BBN, OMR_H2=OMR_H2))
    import os, sys
    if os.path.exists('v6_gw.json') and 'free_w1' in json.load(open('v6_gw.json')) and '--redo-free' not in sys.argv:
        out['free_w1'] = json.load(open('v6_gw.json'))['free_w1']          # reuse the finished free-field result of the first run
    else:
        r1 = history(None, 'free', ks)
        out['free_w1'] = dict(rows=r1, obs=observables(r1, 'free field, symmetric w = 1 bounce'))
    print(json.dumps(out['free_w1']['obs'], indent=1))
    json.dump(out, open('v6_gw.json', 'w'), indent=1, default=float)
    ks = np.exp(np.linspace(math.log(0.05), math.log(6.0), 24))
    for c_in in (8.0, 10.0):
        pot = Pot(V_DE=1e-200, V0=0.3, c_in=c_in, c_out=30.0, P=75.0)
        r2 = history(pot, 'ekp', ks, c_in=c_in)
        out['ekpyrotic_c_in_%g' % c_in] = dict(rows=r2, obs=observables(r2, 'ekpyrotic contraction c_in = %g, logistic well, kination' % c_in))
        print(json.dumps(out['ekpyrotic_c_in_%g' % c_in]['obs'], indent=1))
        json.dump(out, open('v6_gw.json', 'w'), indent=1, default=float)
