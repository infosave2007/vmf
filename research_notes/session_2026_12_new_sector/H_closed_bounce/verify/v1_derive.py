#!/usr/bin/env python3
"""Verifier step 1: independent derivation of the FLRW (any k) equations of the tower from the 2D action.

Method: Taylor-mode automatic differentiation (own truncated power-series arithmetic in (dt, dx), degree <= 4, plus a nilpotent
epsilon for the first variation), 60-digit arithmetic.  No sympy, no jets-by-symbols, no simplification.
Differences from the builder's engine (sympy, ADM fields N, shift, Lambda, comoving chart with N = 1):
  * fields are the metric components themselves, gamma = [[-al, be],[be, la]], and R; E^{ab} = delta(sqrt(-gamma) L)/delta gamma_ab;
  * FLRW in TWO charts: (B) areal chart (t, R): gamma = -dt^2 + (dR - H R dt)^2/(1 - k R^2/a^2), fluid velocity u = (1, H R);
    (A) comoving chart with an arbitrary lapse N(t);
  * a(t), N(t): quartic polynomials with independent random coefficients = a generic OFF-SHELL jet (the EL expressions contain
    at most four t-derivatives);
  * orders n = 1..12 (closed formula for n >= 3) and non-integer n = 7/2, 2.5+ (identity analytic in n).
Euler-Lagrange value at the base point from the six directional variations eta = 1, dt, dx, dt^2/2, dt dx, dx^2/2:
  A_0 = d_1, A_t = d_dt - dt A_0, ..., E = A_0 - D_t A_t - D_x A_x + D_tt A_tt + D_tx A_tx + D_xx A_xx.
Target (units 8 pi G = 1):  E^{ab} = -R^2 sqrt(-gamma) [ (rho_n + p_n) u^a u^b + p_n gamma^{ab} ],  E_R = -4 sqrt(-gamma) R p_n,
rho_n = 3 psi^n,  p_n = -(3 psi^n + 2 n psi^(n-1) (dH/dtau - k/a^2)),  psi = H^2 + k/a^2.
"""
import json, time, random
import mpmath as mp
mp.mp.dps = 60
T0 = time.time()
DEG = 4
KEYS = [(i, j, e) for e in (0, 1) for i in range(DEG+1) for j in range(DEG+1-i)]

class S:
    __slots__ = ('c',)
    def __init__(self, c=None): self.c = c or {}
    @staticmethod
    def const(v): return S({(0, 0, 0): mp.mpf(v)})
    @staticmethod
    def var(which, v0):   # which = 0: t, 1: x
        return S({(0, 0, 0): mp.mpf(v0), ((1, 0, 0) if which == 0 else (0, 1, 0)): mp.mpf(1)})
    def __add__(s, o):
        o = o if isinstance(o, S) else S.const(o)
        c = dict(s.c)
        for k_, v in o.c.items(): c[k_] = c.get(k_, 0) + v
        return S(c)
    __radd__ = __add__
    def __neg__(s): return S({k_: -v for k_, v in s.c.items()})
    def __sub__(s, o): return s + (-(o if isinstance(o, S) else S.const(o)))
    def __rsub__(s, o): return (-s) + o
    def __mul__(s, o):
        if not isinstance(o, S): return S({k_: v*o for k_, v in s.c.items()})
        c = {}
        for (i1, j1, e1), v1 in s.c.items():
            if v1 == 0: continue
            for (i2, j2, e2), v2 in o.c.items():
                if e1 + e2 > 1 or i1 + i2 + j1 + j2 > DEG: continue
                key = (i1+i2, j1+j2, e1+e2)
                c[key] = c.get(key, 0) + v1*v2
        return S(c)
    __rmul__ = __mul__
    def c0(s): return s.c.get((0, 0, 0), mp.mpf(0))
    def _delta(s):
        c0 = s.c0()
        return c0, S({k_: v/c0 for k_, v in s.c.items() if k_ != (0, 0, 0)})
    def powr(s, p):
        c0, d = s._delta()
        out = S.const(1); term = S.const(1); coef = mp.mpf(1)
        for m in range(1, DEG + 3):
            coef = coef*(p - (m-1))/m
            term = term*d
            if not term.c: break
            out = out + term*coef
        return out*(c0**p)
    def inv(s): return s.powr(mp.mpf(-1))
    def __truediv__(s, o):
        if not isinstance(o, S): return s*(1/mp.mpf(o))
        return s*o.inv()
    def __rtruediv__(s, o): return s.inv()*o
    def __pow__(s, p):
        if isinstance(p, int) and p >= 0:
            out = S.const(1)
            for _ in range(p): out = out*s
            return out
        return s.powr(mp.mpf(p))
    def log(s):
        c0, d = s._delta()
        out = S.const(mp.log(c0)); term = S.const(1)
        for m in range(1, DEG + 3):
            term = term*d
            if not term.c: break
            out = out + term*(mp.mpf((-1)**(m+1))/m)
        return out
    def _trig(s, f0, f1, alt):
        # f(c0 + d) by Taylor series with derivatives cycling
        c0 = s.c0(); d = S({k_: v for k_, v in s.c.items() if k_ != (0, 0, 0)})
        ders = alt(c0)
        out = S.const(ders[0]); term = S.const(1); fact = mp.mpf(1)
        for m in range(1, DEG + 3):
            term = term*d; fact *= m
            if not term.c: break
            out = out + term*(ders[m % len(ders)]/fact)
        return out
    def sin(s): return s._trig(None, None, lambda c: [mp.sin(c), mp.cos(c), -mp.sin(c), -mp.cos(c)])
    def sinh(s): return s._trig(None, None, lambda c: [mp.sinh(c), mp.cosh(c)])
    def d(s, which):
        c = {}
        for (i, j, e), v in s.c.items():
            if which == 0 and i > 0: c[(i-1, j, e)] = v*i
            if which == 1 and j > 0: c[(i, j-1, e)] = v*j
        return S(c)
    def eps_part(s): return S({(i, j, 0): v for (i, j, e), v in s.c.items() if e == 1})
    def at(s, i, j): return s.c.get((i, j, 0), mp.mpf(0))

def geom(al, be, la, R):
    g = [[-al, be], [be, la]]
    det = -(al*la) - be*be
    idet = det.inv()
    gi = [[la*idet, -(be*idet)], [-(be*idet), -(al*idet)]]
    dg = [[[g[a][b].d(c) for c in range(2)] for b in range(2)] for a in range(2)]
    Gam = [[[sum((gi[a][d]*(dg[d][b][c] + dg[d][c][b] - dg[b][c][d]) for d in range(2)), S())*mp.mpf('0.5')
             for c in range(2)] for b in range(2)] for a in range(2)]
    def Riem(a, b, c, d):
        r = Gam[a][b][d].d(c) - Gam[a][b][c].d(d)
        for e in range(2):
            r = r + Gam[a][c][e]*Gam[e][b][d] - Gam[a][d][e]*Gam[e][b][c]
        return r
    K2 = (g[0][0]*Riem(0, 1, 0, 1) + g[0][1]*Riem(1, 1, 0, 1))*idet
    dR = [R.d(0), R.d(1)]
    hess = [[dR[a].d(b) - Gam[0][a][b]*dR[0] - Gam[1][a][b]*dR[1] for b in range(2)] for a in range(2)]
    iR = R.inv()
    Sm = [[-(gi[a][0]*hess[0][b] + gi[a][1]*hess[1][b])*iR for b in range(2)] for a in range(2)]
    grad2 = gi[0][0]*dR[0]*dR[0] + gi[0][1]*dR[0]*dR[1]*2 + gi[1][1]*dR[1]*dR[1]
    psi = (1 - grad2)*iR*iR
    return {'sq': (-det).powr(mp.mpf('0.5')), 'K2': K2, 'psi': psi, 'trS': Sm[0][0] + Sm[1][1],
            'detS': Sm[0][0]*Sm[1][1] - Sm[0][1]*Sm[1][0], 'R': R, 'gi': gi}

def Ldens(n, G):
    K2, psi, trS, detS, R = G['K2'], G['psi'], G['trS'], G['detS'], G['R']
    if n == 1:
        L = (K2 + psi + trS*2)*R*R*2
    elif n == 2:
        L = ((K2*psi*4 + detS*8)*R.log() + K2*psi*6 + detS*12 + psi*trS*4 - psi*psi)*R*R*2
    else:
        n_ = mp.mpf(n)
        L = -(R*R)*(psi**(n - 2) if isinstance(n, int) else psi.powr(n_ - 2))*(K2*psi*(2*n_/(n_-2)) + detS*(4*n_*(n_-1)/(n_-2)) - psi*trS*(4*n_) + psi*psi*(2*(2*n_-3)))
    return G['sq']*L

DIRS = {'1': S.const(1), 't': S({(1, 0, 0): mp.mpf(1)}), 'x': S({(0, 1, 0): mp.mpf(1)}), 'tt': S({(2, 0, 0): mp.mpf('0.5')}),
        'tx': S({(1, 1, 0): mp.mpf(1)}), 'xx': S({(0, 2, 0): mp.mpf('0.5')})}
EPS = S({(0, 0, 1): mp.mpf(1)})
dt_, dx_ = DIRS['t'], DIRS['x']

def EL_all(orders, bg):
    """returns {n: {field: E value at the base point}}"""
    names = ['al', 'be', 'la', 'R']
    out = {n: {} for n in orders}
    for q in names:
        dl = {n: {} for n in orders}
        for dname, m in DIRS.items():
            f = dict(bg); f[q] = bg[q] + m*EPS
            G = geom(f['al'], f['be'], f['la'], f['R'])
            for n in orders:
                dl[n][dname] = Ldens(n, G).eps_part()
        for n in orders:
            d = dl[n]
            A0 = d['1']; At = d['t'] - dt_*A0; Ax = d['x'] - dx_*A0
            Att = d['tt'] - dt_*At - DIRS['tt']*A0
            Atx = d['tx'] - dx_*At - dt_*Ax - DIRS['tx']*A0
            Axx = d['xx'] - dx_*Ax - DIRS['xx']*A0
            out[n][q] = A0.at(0, 0) - At.at(1, 0) - Ax.at(0, 1) + 2*Att.at(2, 0) + Atx.at(1, 1) + 2*Axx.at(0, 2)
    return out

def targets(n, G0, u, psi, Hdtau, k_over_a2):
    n_ = mp.mpf(n)
    rho = 3*psi**n_
    p = -(3*psi**n_ + 2*n_*psi**(n_-1)*(Hdtau - k_over_a2))
    gi = [[G0['gi'][a][b].c0() for b in range(2)] for a in range(2)]
    sq = G0['sq'].c0(); R = G0['R'].c0()
    Eup = [[-R**2*sq*((rho + p)*u[i]*u[j] + p*gi[i][j]) for j in range(2)] for i in range(2)]
    return {'al': -Eup[0][0], 'be': 2*Eup[0][1], 'la': Eup[1][1], 'R': -4*sq*R*p}

random.seed(20261211)
def rnd(lo, hi): return mp.mpf(random.randint(int(lo*10**6), int(hi*10**6)))/10**6
def polyt(c):   # series of a quartic polynomial in dt with Taylor coefficients c[j]/j!
    return S({(j, 0, 0): c[j]/mp.factorial(j) for j in range(5)})

res = {}
ORD_B = list(range(1, 13)) + [mp.mpf('3.5'), mp.mpf('2.6')]
tabB = {str(n): 0.0 for n in ORD_B}
sanity = 0.0
for ksign in (1, -1, 0):
    for rep in range(2):
        ca = [rnd(1, 3), rnd(0.5, 2), rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)]
        a = polyt(ca); k0 = ksign*rnd(0.2, 0.9); x0 = rnd(0.2, 0.9)
        X = S.var(1, x0)
        H = a.d(0)/a
        W = 1 - X*X*k0/(a*a)
        bg = {'al': 1 - H*H*X*X/W, 'be': -(H*X/W), 'la': W.inv(), 'R': X}
        G0 = geom(bg['al'], bg['be'], bg['la'], bg['R'])
        H0 = ca[1]/ca[0]; Hd0 = ca[2]/ca[0] - H0**2; psi0 = H0**2 + k0/ca[0]**2
        sanity = max(sanity, float(abs(G0['psi'].c0() - psi0)), float(abs(G0['K2'].c0() - ca[2]/ca[0])))
        E = EL_all(ORD_B, bg)
        for n in ORD_B:
            tg = targets(n, G0, [mp.mpf(1), H0*x0], psi0, Hd0, k0/ca[0]**2)
            for q in tg:
                tabB[str(n)] = max(tabB[str(n)], float(abs(E[n][q] - tg[q])/max(abs(v_) for v_ in tg.values())))
        print('B point', ksign, rep, 'done', round(time.time()-T0, 1), flush=True)
res['chartB_max_relative_residual (6 random off-shell points: k>0, k<0, k=0)'] = tabB
res['chartB_background_sanity |psi-(H^2+k/a^2)|, |K2-addot/a|'] = sanity
print('B', tabB, sanity, flush=True)

ORD_A = [1, 2, 3, 4, 5, 8, mp.mpf('3.5')]
tabA = {str(n): 0.0 for n in ORD_A}
for lab in ('k>0', 'k<0'):
    for rep in range(2):
        ca = [rnd(1, 3), rnd(0.5, 1.5), rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)]
        cn = [rnd(0.5, 2), rnd(-1, 1), rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)]
        a = polyt(ca); Nl = polyt(cn); q0 = rnd(0.3, 1.0); x0 = rnd(0.2, 1.2)
        X = S.var(1, x0)
        Sk = ((X*q0).sin() if lab == 'k>0' else (X*q0).sinh())/q0
        kk = q0**2 if lab == 'k>0' else -q0**2
        bg = {'al': Nl*Nl, 'be': S(), 'la': a*a, 'R': a*Sk}
        G0 = geom(bg['al'], bg['be'], bg['la'], bg['R'])
        # proper-time Hubble rate and its proper-time derivative at t = 0
        H0 = ca[1]/(ca[0]*cn[0])
        Hser = a.d(0)/(a*Nl); Hd0 = Hser.d(0).c0()/cn[0]
        psi0 = H0**2 + kk/ca[0]**2
        E = EL_all(ORD_A, bg)
        for n in ORD_A:
            tg = targets(n, G0, [1/cn[0], mp.mpf(0)], psi0, Hd0, kk/ca[0]**2)
            for q in tg:
                tabA[str(n)] = max(tabA[str(n)], float(abs(E[n][q] - tg[q])/max(abs(v_) for v_ in tg.values())))
        print('A point', lab, rep, 'done', round(time.time()-T0, 1), flush=True)
res['chartA_max_relative_residual (arbitrary lapse; 4 random off-shell points)'] = tabA
print('A', tabA, flush=True)

# negative control: a wrong target (drop the -k/a^2 in the pressure equation) must NOT vanish
ca = [rnd(1, 3), rnd(0.5, 2), rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)]
a = polyt(ca); k0 = rnd(0.2, 0.9); x0 = rnd(0.2, 0.9); X = S.var(1, x0); H = a.d(0)/a; W = 1 - X*X*k0/(a*a)
bg = {'al': 1 - H*H*X*X/W, 'be': -(H*X/W), 'la': W.inv(), 'R': X}
G0 = geom(bg['al'], bg['be'], bg['la'], bg['R'])
H0 = ca[1]/ca[0]; Hd0 = ca[2]/ca[0] - H0**2; psi0 = H0**2 + k0/ca[0]**2
E = EL_all([3], bg)
tgw = targets(3, G0, [mp.mpf(1), H0*x0], psi0, Hd0, mp.mpf(0))
tgw2 = targets(3, G0, [mp.mpf(1), H0*x0], H0**2, Hd0, k0/ca[0]**2)
res['negative_controls (must be far from 0)'] = {
    'pressure eq. without -k/a^2: rel. residual in E_R': float(abs(E[3]['R'] - tgw['R'])/abs(tgw['R'])),
    'psi = H^2 without k/a^2: rel. residual in E_al': float(abs(E[3]['al'] - tgw2['al'])/abs(tgw2['al']))}
print(res['negative_controls (must be far from 0)'])
res['reading'] = ("order n: 3 psi^n = 8 pi G rho_n, 3 psi^n + 2 n psi^(n-1)(dH/dtau - k/a^2) = -8 pi G p_n; summing with c_n ell^(2(n-1)): "
                  "h(psi) = 8 pi G rho/3, h'(psi)(Hdot - k/a^2) = -4 pi G (rho + p), psi = H^2 + k/a^2")
res['runtime_s'] = round(time.time()-T0, 1)
json.dump(res, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print('done')
