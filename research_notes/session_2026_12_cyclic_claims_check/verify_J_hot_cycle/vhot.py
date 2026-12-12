#!/usr/bin/env python3
"""Verifier's own hot-cycle engine (group J check). Written without importing the builder's code.

Units: 8 pi G = 1, rho_c = 1. Gravity law (LQC type, periodic extension through the cuscuton angle):
    E = (1 - cos theta)/2,  H = sin(theta)/(2 sqrt 3)   =>  3 H^2 = E (1 - E),   dtheta/dt = -sqrt(3) (E + P)
theta decreases monotonically: pi = bounce, 0 = turnaround at E = 0, -pi = next bounce (then theta += 2 pi).
Matter: canonical field (phi, v), radiation rr, dust rm, transfer Q_r = c_r |v|^n w(K), Q_m = c_m |v|^n w(K):
    dv/dt = -3 H v - V'(phi) - (c_r + c_m) |v|^(n-2) v w,   drr/dt = -4 H rr + Q_r,   drm/dt = -3 H rm + Q_m
(total energy conserved identically). w = 1 by default; optional delay factor w = 1/(1 + (K/K_d)^2), K = v^2/2.

Two integration modes (both different from the builder's tau-time DOP853):
  'N': independent variable N = ln a, H = sgn sqrt(E(1-E)/3) from the constraint, state [phi, v, ln rr, ln rm]
  'T': independent variable s (ds = sigma0 dt, sigma0 frozen per chunk), state [phi, v, theta, N, rr, rm], H from theta
Integrator: LSODA (scipy solve_ivp) in short chunks, events by own root finding on the dense output.
Process note: the first version used scipy's built-in event handling; it raised 'f(a) and f(b) must have different signs'
for two of 18 starts (large initial radiation). Era events are now located by own code (Hot.crossings); the two terminal
mode switches stay with scipy, with chunk halving if its root finder raises. Physics unchanged.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp

S3 = math.sqrt(3.0)
ETA_IN, ETA_OUT = 0.03, 0.08       # switch N -> T when |H|/sigma < ETA_IN, T -> N when > ETA_OUT; sigma^2 = rho_abs/3


class Pot:
    """u = phi mod P.  V = V_DE exp(-lam (u - u_ref)) - sum over images x = u, u - P of 2 V0 / (exp(c_out x) + exp(-c_in x)).
    The plateau term is not periodic by itself; its jump at u = 0 sits at the bottom of the well and is below 1e-100 of V0."""
    def __init__(self, V_DE=1e-112, V0=0.3, c_in=8.0, c_out=30.0, P=75.0, lam=1.0, u_ref=20.0):
        self.V_DE, self.V0, self.c_in, self.c_out, self.P, self.lam, self.u_ref = V_DE, V0, c_in, c_out, P, lam, u_ref
        self.lnV = math.log(V_DE)

    def VVp(self, phi):
        u = phi % self.P
        e = self.lnV - self.lam*(u - self.u_ref)
        Vpl = math.exp(e) if e > -740 else 0.0
        V = Vpl; Vp = -self.lam*Vpl
        for x in (u, u - self.P):
            a = self.c_out*x; b = -self.c_in*x; m = a if a > b else b
            if m < 720:
                ea = math.exp(a - m); eb = math.exp(b - m); D = ea + eb
                w = 2*self.V0*math.exp(-m)/D
                V -= w; Vp += w*(self.c_out*ea - self.c_in*eb)/D
        return V, Vp

    def params(self):
        return dict(V_DE=self.V_DE, V0=self.V0, c_in=self.c_in, c_out=self.c_out, P=self.P, lam=self.lam, u_ref=self.u_ref)


class Hot:
    def __init__(self, pot, c_r=1e-5, c_m=1e-29, n=4, K_d=None, rtol=1e-10):
        self.pot, self.c_r, self.c_m, self.n, self.K_d, self.rtol = pot, c_r, c_m, n, K_d, rtol
        self.nfev = 0

    def qfac(self, v):
        """returns |v|^n w and |v|^(n-2) v w"""
        av = abs(v)
        w = 1.0
        if self.K_d is not None:
            w = 1.0/(1.0 + (0.5*v*v/self.K_d)**2)
        p = av**(self.n - 2)*w
        return p*v*v, p*v

    # ---------------- mode N
    def rhsN(self, N, y, sgn):
        self.nfev += 1
        phi, v, Lr, Lm = y
        V, Vp = self.pot.VVp(phi)
        rr = math.exp(Lr); rm = math.exp(Lm)
        E = 0.5*v*v + V + rr + rm
        F = E*(1 - E)
        Ffl = 0.25*ETA_IN**2*(0.5*v*v + abs(V) + rr + rm)   # floor, only active beyond the switch point (that part of a chunk is discarded)
        H = sgn*math.sqrt((F if F > Ffl else Ffl)/3.0)
        q, f = self.qfac(v)
        return [v/H, (-3*H*v - Vp - (self.c_r + self.c_m)*f)/H, -4 + self.c_r*q/(rr*H), -3 + self.c_m*q/(rm*H)]

    # ---------------- mode T
    def rhsT(self, s, y, sig0):
        self.nfev += 1
        phi, v, th, N, rr, rm = y
        V, Vp = self.pot.VVp(phi)
        H = math.sin(th)/(2*S3)
        q, f = self.qfac(v)
        EP = v*v + 4.0*rr/3.0 + rm
        return [v/sig0, (-3*H*v - Vp - (self.c_r + self.c_m)*f)/sig0, -S3*EP/sig0, H/sig0, (-4*H*rr + self.c_r*q)/sig0, (-3*H*rm + self.c_m*q)/sig0]

    def dens(self, phi, v, rr, rm):
        V, Vp = self.pot.VVp(phi)
        K = 0.5*v*v
        return K, V, rr, rm, K + V + rr + rm, K + abs(V) + rr + rm

    # era indicator functions of (K, V, rr, rm); each with the direction in which it is recorded
    ERA = (('K=rho_r', lambda K, V, rr, rm: math.log(K + 1e-300) - math.log(rr), -1),
           ('rho_r=rho_m', lambda K, V, rr, rm: math.log(rr) - math.log(rm), -1),
           ('rho_m=rho_phi', lambda K, V, rr, rm: (rm - (K + V))/(K + abs(V) + rr + rm), -1),
           ('today', lambda K, V, rr, rm: (K + V)/(K + abs(V) + rr + rm) - 0.685*(K + V + rr + rm)/(K + abs(V) + rr + rm), +1))

    @staticmethod
    def crossings(sol, g, direction):
        """Own event location (scipy's internal one fails when its dense output disagrees with the step values).
        Sign changes of g between solver step points (actual step values), refined by brentq on the dense output,
        with linear interpolation as fallback. Returns a sorted list of (t, y, sign_after)."""
        from scipy.optimize import brentq
        ts = sol.t; gs = [g(ts[i], sol.y[:, i]) for i in range(len(ts))]
        res = []
        for i in range(len(ts) - 1):
            a, b = gs[i], gs[i + 1]
            if a == 0.0 or a*b >= 0:
                continue
            d = 1 if b > a else -1
            if direction != 0 and d != direction:
                continue
            f = lambda t: g(t, sol.sol(t))
            try:
                tc = brentq(f, ts[i], ts[i + 1], xtol=1e-15, rtol=1e-14)
            except ValueError:
                tc = ts[i] + (ts[i + 1] - ts[i])*a/(a - b)
            res.append((tc, sol.sol(tc), d))
        return res

    def integrate(self, fun, t0, dt, y0, args, atol, gterm):
        """One chunk with a terminal switch event handled by scipy (needed: past the switch point the equations of the
        mode become singular or run through many orders). If scipy's root finder raises, the chunk is halved."""
        for k in range(30):
            try:
                return solve_ivp(fun, (t0, t0 + dt), y0, method='LSODA', args=args, rtol=self.rtol, atol=atol, events=[gterm], dense_output=True)
            except ValueError:
                dt *= 0.5
        return solve_ivp(fun, (t0, t0 + dt), y0, method='LSODA', args=args, rtol=self.rtol, atol=atol, dense_output=True)

    def run(self, u_b=1.0, rr0=1e-30, rm0=1e-30, n_bounces=3, max_chunks=40000, traj=False, dN_chunk=0.5, ds_chunk=1.0, start=None):
        """Start at a bounce (theta = pi, E = 1) and integrate through n_bounces further bounces."""
        pot = self.pot
        if start is None:
            V, _ = pot.VVp(u_b)
            K = 1.0 - V - rr0 - rm0
            st = dict(mode='T', phi=u_b, v=math.sqrt(2*K), th=math.pi, N=0.0, rr=rr0, rm=rm0, sgn=1.0)
        else:
            st = dict(start)
        ev = [('bounce', 0.0, dict(phi=st['phi'], v=st['v'], rr=st['rr'], rm=st['rm'], err=0.0))]
        samples = [] if traj else None
        nb = 0; nchunk = 0; status = 'ok'; maxres = 0.0
        peak = dict(Om_r=0.0, Om_m=0.0)
        rtol = self.rtol
        while nb < n_bounces and nchunk < max_chunks:
            nchunk += 1
            K, V, rr, rm, E, ra = self.dens(st['phi'], st['v'], st['rr'], st['rm'])
            sig0 = math.sqrt(ra/3.0)
            if st['mode'] == 'N':
                sgn = st['sgn']
                y0 = [st['phi'], st['v'], math.log(st['rr']), math.log(st['rm'])]
                N0 = st['N']; N1 = N0 + sgn*dN_chunk
                def gsw(N, y, sgn):
                    K, V, rr, rm, E, ra = self.dens(y[0], y[1], math.exp(y[2]), math.exp(y[3]))
                    return E*(1 - E)/ra - ETA_IN**2
                gsw.terminal = True; gsw.direction = 0
                sol = self.integrate(self.rhsN, N0, sgn*dN_chunk, y0, (sgn,), [1e-12, 1e-4*rtol*sig0, 1e-12, 1e-12], gsw)
                if sol.status < 0:
                    status = 'solver failed (N): ' + str(sol.message); break
                sw = (sol.status == 1)
                Ne = sol.t[-1]; ye = sol.y[:, -1]
                rec = []
                for nm, fn, d in self.ERA:
                    def g(N, y, fn=fn):
                        K, V, rr, rm, E, ra = self.dens(y[0], y[1], math.exp(y[2]), math.exp(y[3]))
                        return fn(K, V, rr, rm)
                    for tc, yc, dd in self.crossings(sol, g, d*int(sgn)):
                        if (tc - Ne)*sgn <= 0:
                            rec.append((tc, nm, yc))
                rec.sort(key=lambda t: t[0]*sgn)
                for tc, nm, yc in rec:
                    ev.append((nm, tc, dict(phi=yc[0], v=yc[1], rr=math.exp(yc[2]), rm=math.exp(yc[3]))))
                st.update(phi=ye[0], v=ye[1], rr=math.exp(ye[2]), rm=math.exp(ye[3]), N=Ne)
                if samples is not None:
                    for Ns in np.linspace(N0, Ne, 9)[1:]:
                        yy = sol.sol(Ns); samples.append((Ns, yy[0], yy[1], math.exp(yy[2]), math.exp(yy[3]), 'N', sgn))
                K, V, rr, rm, E, ra = self.dens(st['phi'], st['v'], st['rr'], st['rm'])
                if sgn > 0 and E > 0:
                    peak['Om_r'] = max(peak['Om_r'], rr/E); peak['Om_m'] = max(peak['Om_m'], rm/E)
                if sw:      # switch to theta mode
                    Ec = min(max(E, 0.0), 1.0)
                    if Ec > 0.5:
                        delta = 2*math.asin(math.sqrt(1 - Ec))
                        th = -math.pi + delta if sgn < 0 else math.pi - delta
                    else:
                        delta = 2*math.asin(math.sqrt(Ec))
                        th = delta if sgn > 0 else -delta
                    st.update(mode='T', th=th)
            else:
                y0 = [st['phi'], st['v'], st['th'], st['N'], st['rr'], st['rm']]
                def gout(s, y, sig0):
                    K, V, rr, rm, E, ra = self.dens(y[0], y[1], max(y[4], 1e-300), max(y[5], 1e-300))
                    H = math.sin(y[2])/(2*S3)
                    return 3*H*H/ra - ETA_OUT**2
                gout.terminal = True; gout.direction = 1
                sol = self.integrate(self.rhsT, 0.0, ds_chunk, y0, (sig0,), [1e-12, 1e-4*rtol*sig0, 1e-4*rtol*sig0, 1e-13, 1e-300, 1e-300], gout)
                if sol.status < 0:
                    status = 'solver failed (T): ' + str(sol.message); break
                sw = (sol.status == 1)
                se = sol.t[-1]; ye = sol.y[:, -1]
                rec = []
                for nm, fn, d in self.ERA:
                    def g(s, y, fn=fn):
                        K, V, rr, rm, E, ra = self.dens(y[0], y[1], max(y[4], 1e-300), max(y[5], 1e-300))
                        return fn(K, V, rr, rm)
                    for tc, yc, dd in self.crossings(sol, g, d):
                        if tc <= se:
                            rec.append((tc, nm, yc))
                for tc, yc, dd in self.crossings(sol, lambda s, y: math.sin(y[2]), 0):
                    if tc <= se:
                        rec.append((tc, 'zero', yc))
                rec.sort(key=lambda t: t[0])
                for tc, nm, yz in rec:
                    if nm == 'zero':
                        Kz, Vz, rrz, rmz, Ez, raz = self.dens(yz[0], yz[1], yz[4], yz[5])
                        if math.cos(yz[2]) < 0:
                            ev.append(('bounce', yz[3], dict(phi=yz[0], v=yz[1], rr=rrz, rm=rmz, err=abs(Ez - 1.0), K=Kz, V=Vz)))
                            nb += 1
                        else:
                            ev.append(('turnaround', yz[3], dict(phi=yz[0], v=yz[1], rr=rrz, rm=rmz, err=abs(Ez)/raz, K=Kz, V=Vz)))
                    else:
                        ev.append((nm, yz[3], dict(phi=yz[0], v=yz[1], rr=max(yz[4], 1e-300), rm=max(yz[5], 1e-300))))
                st.update(phi=ye[0], v=ye[1], th=ye[2], N=ye[3], rr=max(ye[4], 1e-300), rm=max(ye[5], 1e-300))
                K, V, rr, rm, E, ra = self.dens(st['phi'], st['v'], st['rr'], st['rm'])
                maxres = max(maxres, abs(E - math.sin(0.5*st['th'])**2)/ra)   # sin^2(theta/2): no cancellation at tiny theta
                if samples is not None:
                    for ss in np.linspace(0, se, 9)[1:]:
                        yy = sol.sol(ss); samples.append((yy[3], yy[0], yy[1], max(yy[4], 1e-300), max(yy[5], 1e-300), 'T', math.sin(yy[2])))
                if st['th'] < -math.pi:
                    st['th'] += 2*math.pi
                if sw:
                    H = math.sin(st['th'])/(2*S3)
                    st.update(mode='N', sgn=1.0 if H > 0 else -1.0)
        if nchunk >= max_chunks:
            status = 'max_chunks reached'
        out = dict(status=status, chunks=nchunk, nfev=self.nfev, max_constraint_residual_T=maxres, events=ev, peak=peak, final=dict(st))
        if samples is not None:
            out['traj'] = samples
        out['cycles'] = summarise(self, ev)
        return out


G_RH = 106.75


def T_of_rho(rho_r, E_b=3.2e16, g=G_RH):
    return E_b*(30*rho_r/(math.pi**2*g))**0.25


def summarise(model, ev):
    P = model.pot.P
    ev = sorted(enumerate(ev), key=lambda t: t[0])       # keep recording order (chronological by construction)
    ev = [e for _, e in ev]
    idx = [i for i, e in enumerate(ev) if e[0] == 'bounce']
    rows = []
    for a, b in zip(idx[:-1], idx[1:]):
        seg = ev[a:b + 1]; eb, en = seg[0], seg[-1]
        r = dict(u_b=eb[2]['phi'] % P, rr_b=eb[2]['rr'], rm_b=eb[2]['rm'], bounce_err=eb[2]['err'], Delta_N=en[1] - eb[1], u_b_next=en[2]['phi'] % P,
                 rr_b_next=en[2]['rr'], rm_b_next=en[2]['rm'], bounce_err_next=en[2]['err'], dphi_over_P=(en[2]['phi'] - eb[2]['phi'])/P)
        tt = [e for e in seg if e[0] == 'turnaround']
        r['n_turnarounds'] = len(tt)
        def first(name, after_i=0):
            for i, e in enumerate(seg):
                if i > after_i and e[0] == name:
                    return i, e
            return None, None
        it, t = first('turnaround')
        if t is not None:
            r.update(N_turn=t[1] - eb[1], turn_err=t[2]['err'], u_turn=t[2]['phi'] % P, N_contraction=en[1] - t[1], rr_turn=t[2]['rr'], rm_turn=t[2]['rm'])
        ik, k = first('K=rho_r')
        if k is not None and (it is None or ik < it):
            r.update(N_kin=k[1] - eb[1], rho_r_reh=k[2]['rr'], T_reh_GeV=T_of_rho(k[2]['rr']), u_reh=k[2]['phi'] % P)
            ie, e = first('rho_r=rho_m', ik)
            if e is not None and (it is None or ie < it):
                r.update(N_rad=e[1] - k[1], rho_eq=e[2]['rr'])
                im, m = first('rho_m=rho_phi', ie)
                if m is not None and (it is None or im < it):
                    r.update(N_mat=m[1] - e[1], u_mde=m[2]['phi'] % P)
                    if t is not None:
                        r['N_DE'] = t[1] - m[1]
                    i0, t0 = first('today', ie)
                    if t0 is not None and (it is None or i0 < it):
                        K0, V0, rr0, rm0, E0, ra0 = model.dens(t0[2]['phi'], t0[2]['v'], t0[2]['rr'], t0[2]['rm'])
                        r.update(z_eq=(e[2]['rr']/t0[2]['rr'])**0.25 - 1, rr_today=t0[2]['rr'], E_today=E0, w_today=(K0 - V0)/(K0 + V0), N_today=t0[1] - eb[1],
                                 N_today_to_turn=(t[1] - t0[1]) if t is not None else None, T_today_GeV=T_of_rho(t0[2]['rr'], g=3.363), u_today=t0[2]['phi'] % P)
        rows.append(r)
    return rows


def brief(r):
    keys = ('Delta_N', 'N_kin', 'N_rad', 'N_mat', 'N_DE', 'N_contraction', 'z_eq', 'T_reh_GeV', 'u_b', 'u_b_next', 'bounce_err_next', 'turn_err', 'n_turnarounds')
    return {k: r.get(k) for k in keys}
