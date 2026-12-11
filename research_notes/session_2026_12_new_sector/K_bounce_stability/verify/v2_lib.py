#!/usr/bin/env python3
"""Verifier's own evolution code (independent of k_lib.py).
Units ell = 1, rho_c = 1.  Comoving gauge ds^2 = -N^2 dt^2 + Lam^2 dchi^2 + r^2 dOmega^2.
Evolved fields on the staggered grid chi_j = (j+1/2) pi/n:
    rt = r/sin(chi) (even), Lam (even), Ut = U/sin(chi) with U = r_t/N (even), P = Lam_t/(N Lam) (even), u (even), x (even)
Equations (own derivation, v1_derive.py):
    r_t   = N U
    Lam_t = N Lam P
    U_t   = N [ (N'/N) r'/Lam^2 - (r eps^2/2)(3 y + u - 2 u^2) ]
    P_t   = N [ K2 - P^2 ] + (N'/Lam)'/Lam
    u_t   = -3 N (U/r)(u + y)
    x_t   = -(1+w) x N (P + 2 U/r)                (x is EVOLVED; the conservation law is only monitored)
    N = (C/x)^(w/(1+w)),  eps = 1/(1+u),  s = u/(1+u)
Space: centred finite differences of order `order` (6 or 8) with even-parity ghost points at both poles.
Time: scipy RK stepper (DOP853 or RK45), adaptive.
"""
import numpy as np
from scipy.integrate import DOP853, RK45

W = 1.0/3.0

def fd_coeffs(order):
    if order == 4:
        return [2/3, -1/12], [-5/2, 4/3, -1/12]
    if order == 6:
        return [3/4, -3/20, 1/60], [-49/18, 3/2, -3/20, 1/90]
    if order == 8:
        return [4/5, -1/5, 4/105, -1/280], [-205/72, 8/5, -1/5, 8/315, -1/560]
    raise ValueError

class Grid:
    def __init__(self, n, order=6):
        self.n = n; self.h = np.pi/n; self.order = order
        self.chi = (np.arange(n) + 0.5)*self.h
        self.s = np.sin(self.chi); self.c = np.cos(self.chi); self.cot = self.c/self.s
        self.c1, self.c2 = fd_coeffs(order); self.g = order//2
    def ext(self, f):
        g = self.g
        return np.concatenate([f[g-1::-1], f, f[:-g-1:-1]])     # even reflection about both poles
    def d1(self, f):
        g, n = self.g, self.n; fe = self.ext(f); o = np.zeros(n)
        for k, ck in enumerate(self.c1, start=1):
            o += ck*(fe[g+k:g+k+n] - fe[g-k:g-k+n])
        return o/self.h
    def d2(self, f):
        g, n = self.g, self.n; fe = self.ext(f); o = self.c2[0]*f
        for k, ck in enumerate(self.c2[1:], start=1):
            o = o + ck*(fe[g+k:g+k+n] + fe[g-k:g-k+n])
        return o/self.h**2

def background(xb):
    ab2 = (1 + xb)/xb
    C = xb*ab2**2
    a0 = C**0.25
    H0 = -np.sqrt(0.5 - 1/a0**2)
    return dict(xb=xb, ab=np.sqrt(ab2), C=C, a0=a0, H0=H0)

def K_exact_bg(x):
    return 24 - 24*(4*x**3 + 5*x**2 + 4*x + 1)/(x + 1)**4

def initial(G, bg, prof, A):
    a0, H0 = bg['a0'], bg['H0']; c, s = G.c, G.s; one = np.ones(G.n)
    tan_kp = np.zeros(G.n); kap = one/a0**2; Gf = one; tan_up = np.zeros(G.n); u = one.copy()
    if prof == 'P1':
        u = 1 + A*c**2; tan_up = -2*A*s**2
    elif prof == 'P2':
        u = 1 + A*c**3; tan_up = -3*A*c*s**2
    elif prof == 'P3':
        hh = (1 + c)/2
        u = 1 + A*c**2*hh**6; tan_up = -A*s**2*(2*hh**6 + 3*c*hh**5)
    elif prof == 'V1':
        beta = 2*A*a0**2*H0**2
        kap = (1 - beta*c**2)/a0**2; tan_kp = 2*beta*s**2/a0**2; Gf = np.sqrt(1 + beta*s**2)
    elif prof == 'H0':
        pass
    else:
        raise ValueError(prof)
    x = u + tan_up/3
    eps = 1/(1 + u); ss = u*eps
    Hr = -np.sqrt(ss - kap)
    Hp = Hr + (eps**2*tan_up - tan_kp)/(2*Hr)
    rt = a0*one; Lam = a0/Gf; Ut = rt*Hr
    return np.concatenate([rt, Lam, Ut, Hp, u, x])

class Model:
    def __init__(self, G, bg, Y0):
        self.G = G; self.C = bg['C']; self.nfev = 0
        rt, Lam, Ut, P, u, x = np.split(Y0, 6)
        self.f0 = x**(1/(1 + W))*Lam*rt**2
    def K2(self, u, x):
        eps = 1/(1 + u); s = u*eps; y = W*x
        return s*(1 - 9*s + 9*s*s) + 1.5*eps**2*((1 - 6*s)*(y - x) - 2*y) + 9*eps**3*x*y
    def rhs(self, t, Y):
        self.nfev += 1
        G = self.G
        rt, Lam, Ut, P, u, x = np.split(Y, 6)
        N = (self.C/x)**(W/(1 + W))
        lnN = np.log(N)
        nup = G.d1(lnN); nupp = G.d2(lnN)
        rtp = G.d1(rt); Lamp = G.d1(Lam)
        eps = 1/(1 + u); y = W*x
        Hr = Ut/rt
        # r'/sin = rt' + rt cot ;  (N'/N) r'/Lam^2 / sin = nup (rt' + rt cot)/Lam^2
        dUt = N*(nup*(rtp + rt*G.cot)/Lam**2 - 0.5*rt*eps**2*(3*y + u - 2*u*u))
        drt = N*Ut
        dLam = N*Lam*P
        # (N'/Lam)'/Lam = N (nupp + nup^2 - nup Lam'/Lam)/Lam^2
        dP = N*(self.K2(u, x) - P*P + (nupp + nup*nup - nup*Lamp/Lam)/Lam**2)
        du = -3*N*Hr*(u + y)
        dx = -(1 + W)*x*N*(P + 2*Hr)
        return np.concatenate([drt, dLam, dUt, dP, du, dx])
    def diag(self, Y):
        G = self.G
        rt, Lam, Ut, P, u, x = np.split(Y, 6)
        eps = 1/(1 + u); s = u*eps; y = W*x
        K2 = self.K2(u, x)
        B = s*(3*eps - 2) + 1.5*eps**2*(y - x)
        K = 4*K2**2 + 9*eps**4*(x + y)**2 + 4*B**2 + 4*s**2
        r = rt*G.s; Hr = Ut/rt
        rp = G.d1(rt)*G.s + rt*G.c
        Gam = rp/Lam
        up = G.d1(u)
        cM = (G.s*up - 3*(x - u)*rp/rt)/(3*x)                      # sin(chi) [u' - 3 (r'/r)(x-u)] / (3x)
        Up = G.d1(Ut)*G.s + Ut*G.c
        cP = (Up - P*rp)/((np.max(np.abs(Hr)) + np.max(np.abs(P)) + 1e-300)*np.max(rt))
        cH = (Gam**2 - 1 - (Ut*G.s)**2 + r*r*s)/(1 + r*r*(Hr**2 + s))
        cC = x**(1/(1 + W))*Lam*rt**2/self.f0 - 1
        q = u/x
        iK = int(np.argmax(K)); 
        return dict(Kmax=float(K.max()), chiK=float(G.chi[iK]), xK=float(x[iK]), uK=float(u[iK]),
                    qmin=float(q.min()), qmax=float(q.max()), xmax=float(x.max()), xmin=float(x.min()),
                    umin=float(u.min()), umax=float(u.max()), Hr_c=float(Hr[0]), Hr_min=float(Hr.min()),
                    a_c=float(rt[0]), x_c=float(x[0]), Lam_min=float(Lam.min()),
                    nGam=int(np.sum(np.diff(np.sign(Gam)) != 0)),
                    contrast=float((x.max() - x.min())/np.mean(x)),
                    cM=float(np.abs(cM).max()), cP=float(np.abs(cP).max()), cH=float(np.abs(cH).max()),
                    cC=float(np.abs(cC).max()))

def evolve(xb, prof, A, n=128, order=6, rtol=1e-10, method='DOP853', max_step=0.01, max_steps=2000000, t_wall=600.0, nsub=4):
    import time
    G = Grid(n, order); bg = background(xb)
    Y0 = initial(G, bg, prof, A)
    mod = Model(G, bg, Y0)
    St = DOP853 if method == 'DOP853' else RK45
    sol = St(mod.rhs, 0.0, Y0, t_bound=np.inf, rtol=rtol, atol=rtol*1e-3, max_step=max_step)
    d = mod.diag(Y0)
    rec = dict(Kmax_pre=d['Kmax'], Kmax_post=0.0, cmax={k: d[k] for k in ('cM', 'cP', 'cH', 'cC')}, qmin=d['qmin'], qmax=d['qmax'],
               nGam=d['nGam'], t_bounce=None, bounce=None, peak=None, umin=d['umin'], Lam_min=d['Lam_min'])
    status = 'running'; nstep = 0; tw = time.time(); prev = d; prevY = Y0.copy(); prevt = 0.0
    hist = []
    while True:
        try:
            sol.step()
        except Exception as ex:
            status = 'exception'; break
        nstep += 1
        if sol.status == 'failed' or not np.all(np.isfinite(sol.y)):
            status = 'solver_failed'; break
        d = mod.diag(sol.y)
        if not np.isfinite(d['Kmax']):
            status = 'nonfinite'; break
        if rec['t_bounce'] is None and d['Hr_c'] >= 0:
            dense = sol.dense_output(); ta, tb = sol.t_old, sol.t
            for _ in range(60):
                tm = 0.5*(ta + tb)
                if mod.diag(dense(tm))['Hr_c'] < 0: ta = tm
                else: tb = tm
            rec['t_bounce'] = tb; rec['bounce'] = mod.diag(dense(tb))
        if nsub > 0:
            dn_ = sol.dense_output()
            for fr in np.arange(1, nsub + 1)/(nsub + 1.0):
                ds = mod.diag(dn_(sol.t_old + fr*(sol.t - sol.t_old)))
                if ds['Kmax'] > d['Kmax']:
                    for kk in ('Kmax', 'chiK', 'xK', 'uK'): d[kk] = ds[kk]
                d['qmin'] = min(d['qmin'], ds['qmin']); d['qmax'] = max(d['qmax'], ds['qmax'])
        if rec['t_bounce'] is None:
            rec['Kmax_pre'] = max(rec['Kmax_pre'], d['Kmax'])
        else:
            if d['Kmax'] > rec['Kmax_post']:
                rec['Kmax_post'] = d['Kmax']; rec['peak'] = dict(d, t=sol.t)
        for k in rec['cmax']:
            rec['cmax'][k] = max(rec['cmax'][k], d[k])
        rec['qmin'] = min(rec['qmin'], d['qmin']); rec['qmax'] = max(rec['qmax'], d['qmax'])
        rec['nGam'] = max(rec['nGam'], d['nGam']); rec['umin'] = min(rec['umin'], d['umin']); rec['Lam_min'] = min(rec['Lam_min'], d['Lam_min'])
        if nstep % 20 == 0:
            hist.append((sol.t, d['Kmax'], d['qmin'], d['qmax'], d['xmax'], d['umin'], d['a_c'], d['x_c']))
        if d['Hr_min'] > 0 and d['xmax'] <= 1.0:
            dense = sol.dense_output(); ta, tb = sol.t_old, sol.t
            if mod.diag(dense(ta))['xmax'] > 1.0:
                for _ in range(50):
                    tm = 0.5*(ta + tb)
                    if mod.diag(dense(tm))['xmax'] > 1.0: ta = tm
                    else: tb = tm
            Yend = dense(tb); status = 'done'; break
        if nstep >= max_steps: status = 'max_steps'; break
        if time.time() - tw > t_wall: status = 'wall_time'; break
        prevY = sol.y.copy(); prevt = sol.t
    if status != 'done':
        Yend = prevY
    dend = mod.diag(Yend)
    rec.update(status=status, nstep=nstep, nfev=mod.nfev, t_end=float(sol.t), end=dend, xb=xb, prof=prof, A=A, n=n, order=order,
               rtol=rtol, method=method, wall=round(time.time() - tw, 1), hist=hist,
               qdev_end=float(max(abs(dend['qmin'] - 1), abs(dend['qmax'] - 1))))
    rec['Kmax'] = max(rec['Kmax_pre'], rec['Kmax_post'])
    return rec
