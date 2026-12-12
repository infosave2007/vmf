#!/usr/bin/env python3
"""Q3 library: own two-field ekpyrotic model with non-minimal entropic field, delta N through the conversion. GR, M_Pl = 1.
L = -(d phi)^2/2 - W(phi) (d chi)^2/2 - V,
V = -V0 exp(-c phi) S(phi) + V1 chi W(phi) G(phi),   S = 1/(1 + exp(-2c (phi - phi_e))),   G = exp(-(phi - phi_c)^2/(2 w^2)).
  -> the force on chi is the Gaussian kick  -V1 G(phi)  (the factor W in the bending term cancels the 1/W of the kinetic term).
Coupling variants:
  'exp' : W = exp(-b (phi - phi_c))                       (W keeps growing in the kinetic phase; field space is hyperbolic)
  'sat' : W = (1 + exp(lam (phi - phi_e)))^(-b/lam)       (W = exp(-b(phi - phi_e)) in the ekpyrotic phase, W -> 1 after it; flat field space at conversion)
b = c (1 + Delta), Delta from n_s = 1 - 2 Delta eps/(eps - 1), eps = c^2/2.
Scaling solution: a = (-t)^p, p = 2/c^2, phi = phi_e + (2/c) ln(-t); the ekpyrotic phase ends at t ~ -1 (phi = phi_e = 3), then kinetic phase,
bending feature at phi_c = 0 (about 1.2 e-folds of kinetic contraction later).
delta N: initial slice t_i = -100 with chi = chi0 + d, chi_dot = 0 (flat and uniform density: V does not depend on chi there),
final slice H = H_f.  f_NL = (5/6) N_chichi / N_chi^2.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp

PHI_E, PHI_C = 3.0, 0.0
NS_TARGET = 0.9649


def delta_for_ns(c, ns=NS_TARGET):
    eps = c*c/2
    return (1 - ns)*(eps - 1)/(2*eps)


def make(c, V1, w, variant='sat', Delta=None):
    if Delta is None:
        Delta = delta_for_ns(c)
    b = c*(1 + Delta); p = 2/c**2
    V0 = p*(1 - 3*p)*math.exp(c*PHI_E)
    lam = 2*c

    def Wf(ph):
        if variant == 'exp':
            W = math.exp(-b*(ph - PHI_C))
            return W, -b*W
        u = lam*(ph - PHI_E)
        if u > 500:
            W = math.exp(-b*(ph - PHI_E)); return W, -b*W
        e = math.exp(u)
        W = (1 + e)**(-b/lam)
        return W, -b*e/(1 + e)*W

    def V_all(ph, ch):
        u = lam*(ph - PHI_E)
        S = 1/(1 + math.exp(-u)) if u > -500 else 0.0
        E = -V0*math.exp(-c*ph) if S > 0 else 0.0
        x = ph - PHI_C
        G = math.exp(-x*x/(2*w*w))
        W, W1 = Wf(ph)
        V = E*S + V1*ch*W*G
        Vp = E*S*(-c + lam*(1 - S)) + V1*ch*G*(W1 - W*x/(w*w))
        Vc = V1*W*G
        return V, Vp, Vc, W, W1

    def rhs(t, y):
        ph, pd, ch, cd, H, N = y
        V, Vp, Vc, W, W1 = V_all(ph, ch)
        return [pd, -3*H*pd + 0.5*W1*cd*cd - Vp, cd, -(3*H + W1*pd/W)*cd - Vc/W, -0.5*(pd*pd + W*cd*cd), H]
    return dict(b=b, p=p, V0=V0, Delta=Delta, V_all=V_all, rhs=rhs, Wf=Wf)


def run(c, V1, w, variant, chi0, Hf=-1e4, ti=-100.0, rtol=1e-12, track_angle=False):
    m = make(c, V1, w, variant)
    ph = PHI_E + (2/c)*math.log(-ti); pd = 2/(c*ti)
    V, _, _, W, _ = m['V_all'](ph, chi0)
    H = -math.sqrt((0.5*pd*pd + V)/3)
    ev = lambda t, y: y[4] - Hf
    ev.terminal = True
    sol = solve_ivp(m['rhs'], (ti, 50.0), [ph, pd, chi0, 0.0, H, 0.0], method='DOP853', rtol=rtol, atol=1e-16, events=ev,
                    dense_output=track_angle)
    if sol.status != 1:
        raise RuntimeError('final slice not reached: status %d t=%g' % (sol.status, sol.t[-1]))
    y = sol.y_events[0][0]
    V, _, _, W, _ = m['V_all'](y[0], y[2])
    cons = abs(3*y[4]**2 - (0.5*y[1]**2 + 0.5*W*y[3]**2 + V))/(3*y[4]**2)
    res = dict(N=float(y[5]), constraint=float(cons), final_angle=float(math.atan2(math.sqrt(W)*abs(y[3]), abs(y[1]))), phi_f=float(y[0]), chi_f=float(y[2]))
    if track_angle:
        ang_max = 0.0; N1 = N2 = None; th_prev = 0.0
        ts = sol.t
        tt = np.concatenate([np.linspace(ts[i], ts[i+1], 6)[:-1] for i in range(len(ts)-1)] + [[ts[-1]]])
        ths = []; Ns = []; eps_min = 1e9
        for t in tt:
            yy = sol.sol(t)
            W = m['Wf'](yy[0])[0]
            th = math.atan2(math.sqrt(W)*abs(yy[3]), abs(yy[1]))
            ths.append(th); Ns.append(yy[5])
        ths = np.array(ths); Ns = np.array(Ns)
        res['angle_max'] = float(ths.max())
        # duration of the bending: e-folds of contraction during which the angle rises from 5% to 95% of its maximum (first passage)
        i_max = int(np.argmax(ths))
        up = ths[:i_max + 1]
        try:
            i5 = int(np.argmax(up >= 0.05*ths.max())); i95 = int(np.argmax(up >= 0.95*ths.max()))
            res['conversion_efolds_5_95'] = float(abs(Ns[i95] - Ns[i5]))
        except Exception:
            res['conversion_efolds_5_95'] = None
    return res


def calibrate_K(c, w, variant):
    """first-order turning angle per unit V1: K = angle_max/V1 for a tiny V1 on the chi0 = 0 background"""
    V1 = 1e-5
    r = run(c, V1, w, variant, 0.0, rtol=1e-12, track_angle=True)
    return r['angle_max']/V1


def derivs(c, V1, w, variant, h=2e-3, Hf=-1e4, rtol=1e-12):
    Ns = {}
    for mm in (-2, -1, 0, 1, 2):
        r = run(c, V1, w, variant, mm*h, Hf=Hf, rtol=rtol)
        Ns[mm] = r['N']
        if mm == 0:
            r0 = r
    N1 = (-Ns[2] + 8*Ns[1] - 8*Ns[-1] + Ns[-2])/(12*h)
    N2 = (-Ns[2] + 16*Ns[1] - 30*Ns[0] + 16*Ns[-1] - Ns[-2])/(12*h*h)
    N2b = (Ns[1] - 2*Ns[0] + Ns[-1])/(h*h)
    N3 = (Ns[2] - 2*Ns[1] + 2*Ns[-1] - Ns[-2])/(2*h**3)
    return dict(N_chi=float(N1), N_chichi=float(N2), N_chichi_3pt=float(N2b), N_chichichi=float(N3),
                fNL=float(5*N2/(6*N1*N1)), fNL_3pt=float(5*N2b/(6*N1*N1)),
                gNL=float(25*N3/(54*N1**3)), constraint=r0['constraint'], final_angle=r0['final_angle'], N0=float(Ns[0]))


def amplitude(c, N_chi, variant, N_piv=60.0):
    """A_s in model units (t_end = -1): A_s = N_chi^2 (1-p)^2 exp(-(1-n_s) N_piv) / (4 pi^2 t_end^2 W(phi_e));
    returns also |V_end|^(1/4) in units of M_Pl after rescaling the time unit to A_s = 2.1e-9."""
    m = make(c, 0.0, 1.0, variant)
    p = m['p']
    We = m['Wf'](PHI_E)[0] if variant == 'exp' else 1.0   # for 'sat' the ekpyrotic branch is exp(-b(phi-phi_e)) -> 1 at phi_e
    A_model = N_chi**2*(1 - p)**2*math.exp(-(1 - NS_TARGET)*N_piv)/(4*math.pi**2*We)
    T2 = A_model/2.1e-9                 # (time unit)^2 in Planck units
    V_end_model = p*(1 - 3*p)           # |V| on the scaling solution at t = -1
    rho_end_model = 3*p*p
    return dict(A_s_model=A_model, V_end_quarter_MPl=(V_end_model/T2)**0.25, rho_end_quarter_MPl=(rho_end_model/T2)**0.25,
                time_unit_Planck=math.sqrt(T2))
