#!/usr/bin/env python3
"""Hot-cycle engine for task J (builder P). Independent of glib.py/vlib.py (ideas reused: law form of verify_G).
Units: 8 pi G = 1, rho_c = 1 (densities in rho_c, field in M_Pl, time in M_Pl/sqrt(rho_c)).

Gravity (cuscuton constraint written as a 'law'):  3 H^2 = F(E),  Hdot = -(E+P) F'(E)/2,  mu^2 chidot = (1 - F'(E)) (E+P).
Matter: E = v^2/2 + V(phi) + rho_r + rho_m,  E+P = v^2 + 4/3 rho_r + rho_m,  v = phidot.
Reheating (phenomenological, dissipative):
    vdot  = -3 H v - V'(phi) - (c_r + c_m) v^3
    rho_r' = -4 H rho_r + c_r v^4,   rho_m' = -3 H rho_m + c_m v^4       (total energy conserved identically)
In physical units Q = c v^4 / (sqrt(rho_c) M_Pl).

Numerics: state y = [phi, v, H, N, R, M], R = rho_r e^{4N}, M = rho_m e^{3N} (comoving, N reset to 0 at every turnaround).
Independent variable tau, d tau = sigma dt, sigma^2 = (v^2/2 + |V| + rho_r + rho_m)/3.
Mode 'c': H = sign * sqrt(F(E)/3) from the constraint (no drift over 112 orders).  Mode 'i': H integrated by Raychaudhuri
(needed where F(E) -> 0: bounce and turnaround). Switch c -> i when F/rho_abs < ETA_IN, i -> c when 3H^2/rho_abs > ETA_OUT.
DOP853 stepped manually; absolute tolerances follow the running scale.
"""
import math
import numpy as np
from scipy.integrate import DOP853
from scipy.optimize import brentq

ETA_IN, ETA_OUT = 3e-3, 1e-2


class Pot:
    """u = phi mod P.  V = V_DE exp(-lam g(u)) - V0 [exp(-W(u)) + exp(-W(u-P))]
    W(x) = a1 (sqrt(x^2+b^2) - b) + a2 x, a1 = (c_out+c_in)/2, a2 = (c_out-c_in)/2  (slope c_out for x>0, c_in for x<0)
    g(u) = (P/pi) [S(x_ref) - S(x)], x = 2 pi (u-u_c)/P, S = atan2(r sin x, 1 - r cos x)  (sawtooth, slope about +1), g(u_ref) = 0."""
    def __init__(self, V_DE=1e-112, V0=0.1, c_in=10.0, c_out=40.0, b=0.05, P=60.0, lam=0.75, u_ref=18.0, r=0.9, u_c=3.0):
        self.V_DE, self.V0, self.c_in, self.c_out, self.b, self.P, self.lam, self.u_ref, self.r, self.u_c = V_DE, V0, c_in, c_out, b, P, lam, u_ref, r, u_c
        self.a1, self.a2 = 0.5*(c_out + c_in), 0.5*(c_out - c_in)
        self.w = 2*math.pi/P
        self.S_ref = self._S(self.w*(u_ref - u_c))[0]
        self.lnVDE = math.log(V_DE)

    def _S(self, x):
        r = self.r; s, c = math.sin(x), math.cos(x)
        return math.atan2(r*s, 1 - r*c), r*(c - r)/(1 - 2*r*c + r*r)

    def g(self, u):
        S, Sp = self._S(self.w*(u - self.u_c))
        return (self.P/math.pi)*(self.S_ref - S), -2.0*Sp

    def VVp(self, phi):
        u = phi % self.P
        g, gp = self.g(u)
        e = self.lnVDE - self.lam*g
        Vpl = math.exp(e) if e > -700 else 0.0
        V = Vpl; Vp = -self.lam*gp*Vpl
        for x in (u, u - self.P):
            q = math.sqrt(x*x + self.b*self.b)
            W = self.a1*(q - self.b) + self.a2*x
            if W < 700:
                ew = self.V0*math.exp(-W)
                V -= ew; Vp += ew*(self.a1*x/q + self.a2)
        return V, Vp

    def params(self):
        return dict(V_DE=self.V_DE, V0=self.V0, c_in=self.c_in, c_out=self.c_out, b=self.b, P=self.P, lam=self.lam, u_ref=self.u_ref, r=self.r, u_c=self.u_c)


class LawLQC:
    name = 'LQC: F = E (1 - E)'
    def FdF(self, E):
        return E*(1 - E), 1 - 2*E


class LawScreenA:
    """F = E (1 - E) / (1 + 2 d0 exp(-E/Es)).  F'(0) = 1/(1 + 2 d0)."""
    def __init__(self, Es, d0=1.0):
        self.Es, self.d0 = Es, d0; self.name = 'screen A: E(1-E)/(1+2 d0 exp(-E/Es)), Es=%g, d0=%g' % (Es, d0)
    def FdF(self, E):
        x = E/self.Es
        s = 2*self.d0*math.exp(-x) if x < 700 else 0.0
        den = 1 + s
        F = E*(1 - E)/den
        dF = (1 - 2*E)/den + E*(1 - E)*(s/self.Es)/den**2
        return F, dF


class LawScreenB:
    """Monotone deviation: F = E (1 - E) - (1 - g) Es (1 - exp(-E/Es)).  F'(0) = g, 1 - F' = 2E + (1-g) exp(-E/Es) > 0."""
    def __init__(self, Es, g=1/3):
        self.Es, self.g = Es, g; self.name = 'screen B: E(1-E) - (1-g) Es (1-exp(-E/Es)), Es=%g, g=%g' % (Es, g)
    def FdF(self, E):
        x = E/self.Es
        ex = math.exp(-x) if x < 700 else 0.0
        F = E*(1 - E) + (1 - self.g)*self.Es*math.expm1(-x) if x < 700 else E*(1 - E) - (1 - self.g)*self.Es
        return F, 1 - 2*E - (1 - self.g)*ex


class Hot:
    def __init__(self, pot, law=None, c_r=1e-6, c_m=1e-30, rtol=1e-10, max_step=0.25):
        self.pot, self.law = pot, law if law is not None else LawLQC()
        self.c_r, self.c_m, self.rtol, self.max_step = c_r, c_m, rtol, max_step
        self.mode, self.sgn = 'i', 1.0
        self.nfev = 0

    # ---- local quantities
    def dens(self, y):
        phi, v, H, N, R, M = y
        V, Vp = self.pot.VVp(phi)
        K = 0.5*v*v
        rr = R*math.exp(-4*N); rm = M*math.exp(-3*N)
        E = K + V + rr + rm
        return K, V, Vp, rr, rm, E, K + abs(V) + rr + rm

    def Hof(self, y, F):
        if self.mode == 'i':
            return y[2]
        return self.sgn*math.sqrt(max(F, 0.0)/3.0)

    def rhs(self, tau, y):
        self.nfev += 1
        phi, v, H, N, R, M = y
        K, V, Vp, rr, rm, E, ra = self.dens(y)
        F, dF = self.law.FdF(E)
        Hh = self.Hof(y, F)
        sig = math.sqrt(ra/3.0)
        v2 = v*v; v4 = v2*v2
        EP = v2 + 4.0*rr/3.0 + rm
        dH = -0.5*EP*dF if self.mode == 'i' else 0.0
        return np.array([v, -3*Hh*v - Vp - (self.c_r + self.c_m)*v2*v, dH, Hh, self.c_r*v4*math.exp(4*N), self.c_m*v4*math.exp(3*N)])/sig

    def atol(self, y):
        K, V, Vp, rr, rm, E, ra = self.dens(y)
        s = math.sqrt(ra)
        e = self.rtol*1e-3
        return np.array([1e-13, e*s, e*s, 1e-13, 1e-300, 1e-300])

    def bounce_state(self, u_b, rho_r=0.0, rho_m=0.0):
        V, _ = self.pot.VVp(u_b)
        K = 1.0 - V - rho_r - rho_m
        if K <= 0:
            raise ValueError('no kinetic energy at the bounce')
        return np.array([u_b, math.sqrt(2*K), 0.0, 0.0, max(rho_r, 1e-200), max(rho_m, 1e-200)])

    # ---- driver
    def run(self, y0, n_bounces=3, tau_max=4000.0, max_steps=400000, traj=False, stop_on_stall=True, Omega_today=0.685):
        """Integrate from a bounce. Returns dict with 'cycles' (bounce-to-bounce summaries), 'events', optional 'traj'."""
        y = np.array(y0, float); tau = 0.0
        self.mode, self.sgn = 'i', 1.0
        Noff = 0.0                                  # cumulative N = y[3] + Noff
        ev = []                                      # (name, tau, Ncum, state copy, extra)
        samples = [] if traj else None
        maxres_i = 0.0
        K, V, Vp, rr, rm, E, ra = self.dens(y)
        ev.append(('bounce', 0.0, 0.0, y.copy(), {'bounce_err': abs(E - 1.0)}))
        # running sign functions for era events
        def gfun(yy):
            K, V, Vp, rr, rm, E, ra = self.dens(yy)
            return (K - rr, rr - rm, rm - (K + V), (K + V) - Omega_today*E, yy[2] if self.mode == 'i' else self.sgn)
        g_old = gfun(y)
        peak = {'Om_r': 0.0, 'Om_m': 0.0, 'Om_phi_min_after_rad': 1.0}
        solver = DOP853(self.rhs, tau, y, np.inf, rtol=self.rtol, atol=self.atol(y), max_step=self.max_step, first_step=1e-6)
        nb = 0; nstep = 0; status = 'ok'
        while nb < n_bounces:
            solver.atol = self.atol(solver.y)
            msg = solver.step(); nstep += 1
            if solver.status == 'failed':
                status = 'solver failed: %s' % msg; break
            y = solver.y; tau = solver.t
            K, V, Vp, rr, rm, E, ra = self.dens(y)
            F, dF = self.law.FdF(E)
            if self.mode == 'i':
                maxres_i = max(maxres_i, abs(3*y[2]**2 - F)/ra)
            if self.mode == 'c' and E > 0 and self.sgn > 0:
                peak['Om_r'] = max(peak['Om_r'], rr/E); peak['Om_m'] = max(peak['Om_m'], rm/E)
            if samples is not None:
                samples.append((tau, y[3] + Noff, y.copy(), self.mode, self.Hof(y, F), E, K, V, rr, rm, dF, F))
            g_new = gfun(y)
            names = ('K=rho_r', 'rho_r=rho_m', 'rho_m=rho_phi', 'today', 'H=0')
            sol = None; renorm = None
            for i, nm in enumerate(names):
                if g_old[i]*g_new[i] < 0:
                    if sol is None:
                        sol = solver.dense_output()
                    fi = lambda tt, i=i: gfun(sol(tt))[i]
                    try:
                        te = brentq(fi, solver.t_old, solver.t, xtol=1e-14, rtol=1e-14)
                    except ValueError:
                        te = solver.t
                    ye = sol(te)
                    Ke, Ve, Vpe, rre, rme, Ee, rae = self.dens(ye)
                    extra = {'dir': 1 if g_new[i] > 0 else -1, 'rho_r': rre, 'rho_m': rme, 'K': Ke, 'V': Ve, 'E': Ee, 'rho_abs': rae}
                    name = nm
                    if nm == 'H=0':
                        if g_new[i] > 0:
                            name = 'bounce'; extra['bounce_err'] = abs(Ee - 1.0)
                        else:
                            name = 'turnaround'; extra['turn_err'] = abs(self.law.FdF(Ee)[0])/rae; extra['E_over_abs'] = Ee/rae
                            extra['G_R'] = self.law.FdF(Ee)[1]
                            renorm = ye[3]
                    ev.append((name, te, ye[3] + Noff, np.array(ye), extra))
                    if name == 'bounce':
                        nb += 1
            g_old = g_new
            restart = False
            if renorm is not None:                    # turnaround inside the last step: reset N (rho_r, rho_m unchanged)
                y = y.copy(); y[4] *= math.exp(-4*renorm); y[5] *= math.exp(-3*renorm); y[3] -= renorm; Noff += renorm
                restart = True
            # mode switching at the step end
            eta = F/ra
            if self.mode == 'c' and eta < ETA_IN:
                y = y.copy(); y[2] = self.sgn*math.sqrt(max(F, 0.0)/3.0); self.mode = 'i'; restart = True
            elif self.mode == 'i' and 3*y[2]**2/ra > ETA_OUT:
                self.sgn = 1.0 if y[2] > 0 else -1.0; self.mode = 'c'; restart = True
            if restart:
                solver = DOP853(self.rhs, tau, y, np.inf, rtol=self.rtol, atol=self.atol(y), max_step=self.max_step, first_step=min(solver.h_abs, self.max_step))
                g_old = gfun(y)
            if tau > tau_max:
                status = 'tau_max reached'; break
            if nstep > max_steps:
                status = 'max_steps reached'; break
        out = {'status': status, 'steps': nstep, 'nfev': self.nfev, 'max_constraint_residual_in_integrated_windows': maxres_i,
               'events': ev, 'peak': peak, 'final': {'tau': tau, 'Ncum': float(y[3] + Noff), 'y': y.tolist(), 'mode': self.mode, 'sgn': self.sgn,
                                                     'E': E, 'K': K, 'V': V, 'rho_r': rr, 'rho_m': rm}}
        if samples is not None:
            out['traj'] = samples
        out['cycles'] = summarise(self, ev)
        return out


G_RH = 106.75


def T_of_rho(rho_r_in_rho_c, E_b_GeV=3.2e16, g=G_RH):
    return E_b_GeV*(30*rho_r_in_rho_c/(math.pi**2*g))**0.25


def summarise(model, ev):
    """Bounce-to-bounce summaries from the event list."""
    P = model.pot.P
    idx = [i for i, e in enumerate(ev) if e[0] == 'bounce']
    rows = []
    for a, b in zip(idx[:-1], idx[1:]):
        seg = ev[a:b + 1]
        eb, en = seg[0], seg[-1]
        r = {'N_b': eb[2], 'u_b': float(eb[3][0] % P), 'bounce_err': eb[4]['bounce_err'], 'Delta_N': en[2] - eb[2], 'Delta_phi/P': float((en[3][0] - eb[3][0])/P),
             'u_b_next': float(en[3][0] % P), 'bounce_err_next': en[4]['bounce_err'], 'tau_cycle': en[1] - eb[1]}
        def first(name, direction=None, after=0.0):
            for e in seg[1:]:
                if e[0] == name and e[2] >= after and (direction is None or e[4].get('dir') == direction):
                    return e
            return None
        tk = first('K=rho_r', -1)
        tt = first('turnaround')
        r['n_turnarounds'] = sum(1 for e in seg if e[0] == 'turnaround')
        if tt is not None:
            r.update({'N_turn': tt[2] - eb[2], 'turn_err': tt[4]['turn_err'], 'u_turn': float(tt[3][0] % P), 'G_R_turn': tt[4]['G_R'],
                      'E_turn': tt[4]['E'], 'N_contraction': en[2] - tt[2], 'rho_r_turn': tt[4]['rho_r'], 'rho_m_turn': tt[4]['rho_m']})
        if tk is not None and (tt is None or tk[2] < tt[2]):
            r.update({'N_kin': tk[2] - eb[2], 'rho_r_reh': tk[4]['rho_r'], 'T_reh_GeV(E_b=3.2e16)': T_of_rho(tk[4]['rho_r']), 'u_at_reh': float(tk[3][0] % P)})
            te = first('rho_r=rho_m', -1, after=tk[2])
            if te is not None and (tt is None or te[2] < tt[2]):
                r.update({'N_rad': te[2] - tk[2], 'rho_eq': te[4]['rho_r']})
                tm = first('rho_m=rho_phi', -1, after=te[2])
                if tm is not None and (tt is None or tm[2] < tt[2]):
                    r.update({'N_mat': tm[2] - te[2], 'V_at_mde': tm[4]['V'], 'u_at_mde': float(tm[3][0] % P)})
                    if tt is not None:
                        r['N_DE'] = tt[2] - tm[2]
                    t0 = first('today', 1, after=te[2])
                    if t0 is not None:
                        r.update({'N_today_after_mde': t0[2] - tm[2], 'z_eq': (te[4]['rho_r']/t0[4]['rho_r'])**0.25 - 1, 'rho_r_today': t0[4]['rho_r'],
                                  'E_today': t0[4]['E'], 'T_today_GeV(g=3.363)': T_of_rho(t0[4]['rho_r'], g=3.363), 'N_today_to_turn': (tt[2] - t0[2]) if tt is not None else None})
        r['rho_r_b_next'] = en[4]['rho_r']; r['rho_m_b_next'] = en[4]['rho_m']
        rows.append(r)
    return rows
