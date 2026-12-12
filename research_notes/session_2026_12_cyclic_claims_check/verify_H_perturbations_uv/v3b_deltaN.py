#!/usr/bin/env python3
"""V3b: conversion of the entropy perturbation into curvature and local f_NL by the separate-universe (delta N) method.
This is a different route from the builder's linear two-field mode equations.
Model (GR, M_Pl = 1): L = -(d phi)^2/2 - exp(-b phi)(d chi)^2/2 - V,
  V = -V0 exp(-c phi) S(phi) + V1 chi G(phi) (1 + beta chi),  S = 1/(1 + exp(-2c (phi - phi_e))),  G = exp(-phi^2/(2 w^2)).
Ekpyrotic scaling solution until phi_e = 3 (t about -1), then kinetic contraction, localized bending feature at phi = 0, free kinetic phase after.
NOTE: the first version stopped the integration at t = 0; the crunch of the kinetic phase is later (t about +1.5), fixed: t_end = 50 with the H event.
zeta = delta N from the initial slice (t_i = -100, chi = chi0 + d, everything else equal: flat and uniform-density because V does not depend on chi there)
to the final slice H = H_f.  f_NL = (5/6) N_chichi / N_chi^2.
Parameters chosen before the run: c in {4.0, 5.07}, Delta = b/c - 1 = 0.0154 (c=4) or 0.0162 (c=5.07) [values fitted to n_s = 0.9649 in v3a],
V1 in {10, 30, 60, 120}, w in {0.3, 0.6}, beta in {0, 1}; H_f = -1e4 with convergence check at -1e3 and -1e5.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp


def make(c, Delta, V1, w, beta, phi_e=3.0):
    b = c*(1 + Delta); p = 2/c**2
    V0 = p*(1 - 3*p)*np.exp(c*phi_e)          # scaling solution passes phi_e at t = -1
    lam = 2*c

    def V_all(ph, ch):
        S = 1/(1 + np.exp(-lam*(ph - phi_e)))
        E = -V0*np.exp(-c*ph)
        G = np.exp(-ph*ph/(2*w*w))
        V = E*S + V1*ch*(1 + beta*ch)*G
        Vp = E*S*(-c + lam*(1 - S)) + V1*ch*(1 + beta*ch)*G*(-ph/(w*w))
        Vc = V1*(1 + 2*beta*ch)*G
        return V, Vp, Vc

    def rhs(t, y):
        ph, pd, ch, cd, H, N = y
        V, Vp, Vc = V_all(ph, ch)
        eb = np.exp(-b*ph)
        return [pd, -3*H*pd - 0.5*b*eb*cd*cd - Vp, cd, -(3*H - b*pd)*cd - Vc/eb, -0.5*(pd*pd + eb*cd*cd), H]
    return b, p, V0, V_all, rhs


def N_of(c, Delta, V1, w, beta, chi0, Hf=-1e4, ti=-100.0, rtol=1e-13):
    b, p, V0, V_all, rhs = make(c, Delta, V1, w, beta)
    ph = 3.0 + (2/c)*np.log(-ti); pd = 2/(c*ti)
    V, _, _ = V_all(ph, chi0)
    H = -np.sqrt((0.5*pd*pd + V)/3)
    ev = lambda t, y: y[4] - Hf
    ev.terminal = True
    sol = solve_ivp(rhs, (ti, 50.0), [ph, pd, chi0, 0.0, H, 0.0], method='DOP853', rtol=rtol, atol=1e-16, events=ev)
    assert sol.status == 1, (sol.status, sol.message, sol.t[-1], sol.y[:, -1])
    y = sol.y_events[0][0]
    V, _, _ = V_all(y[0], y[2])
    eb = np.exp(-b*y[0])
    cons = abs(3*y[4]**2 - (0.5*y[1]**2 + 0.5*eb*y[3]**2 + V))/(3*y[4]**2)
    ang = np.arctan2(np.sqrt(eb)*y[3], -y[1])
    return y[5], cons, ang, y


def derivs(c, Delta, V1, w, beta, h=2e-3, Hf=-1e4):
    Ns = {}
    for m in (-2, -1, 0, 1, 2):
        Ns[m], cons, ang, y = N_of(c, Delta, V1, w, beta, m*h, Hf=Hf)
        if m == 0:
            cons0, ang0 = cons, ang
    N1 = (-Ns[2] + 8*Ns[1] - 8*Ns[-1] + Ns[-2])/(12*h)
    N2 = (-Ns[2] + 16*Ns[1] - 30*Ns[0] + 16*Ns[-1] - Ns[-2])/(12*h*h)
    N2b = (Ns[1] - 2*Ns[0] + Ns[-1])/(h*h)
    return dict(N_chi=float(N1), N_chichi=float(N2), N_chichi_3pt=float(N2b), fNL=float(5*N2/(6*N1*N1)) if N1 != 0 else None,
                constraint=float(cons0), final_angle_rad=float(ang0), N0=float(Ns[0]))


if __name__ == '__main__':
    out = {'runs': [], 'convergence': []}
    for c, Delta in ((4.0, 0.0154), (5.07, 0.0162)):
        for w in (0.3, 0.6):
            for V1 in (10.0, 30.0, 60.0, 120.0):
                for beta in (0.0, 1.0):
                    try:
                        r = derivs(c, Delta, V1, w, beta)
                    except AssertionError as ex:
                        r = {'error': str(ex)[:200]}
                    r.update(dict(c=c, Delta=Delta, V1=V1, w=w, beta=beta))
                    out['runs'].append(r)
                    if 'error' in r:
                        print('c=%.2f w=%.1f V1=%5.0f beta=%.0f ERROR %s' % (c, w, V1, beta, r['error'][:80]))
                    else:
                        print('c=%.2f w=%.1f V1=%5.0f beta=%.0f  N_chi=%+.4e N_chichi=%+.4e (3pt %+.4e) fNL=%+9.3f angle=%+.3f constr=%.1e' % (c, w, V1, beta, r['N_chi'], r['N_chichi'], r['N_chichi_3pt'], r['fNL'], r['final_angle_rad'], r['constraint']), flush=True)
    for Hf in (-1e3, -1e4, -1e5):
        for h in (1e-3, 2e-3, 4e-3):
            r = derivs(4.0, 0.0154, 60.0, 0.6, 0.0, h=h, Hf=Hf)
            r.update(dict(Hf=Hf, h=h)); out['convergence'].append(r)
            print('conv Hf=%g h=%g N_chi=%+.6e fNL=%+.4f' % (Hf, h, r['N_chi'], r['fNL']))
    json.dump(out, open('v3b_deltaN.json', 'w'), indent=1)
