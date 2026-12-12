# Verifier, Q5: thawing quintessence (w0, wa) for three potentials, and distance from DESI DR2.
# Own route: integration in N = ln a of (phi, phi') with V normalised to 1 and "today" defined by Omega_phi = target
# (scaling freedom, no shooting).  DESI numbers typed in from my own reading of 2503.14738 (Table IV, eqs. 24-28, A1-A2).
import json, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, brentq

# ---------------- thawing solver ----------------
def pot(kind, par):
    if kind == 'exp':
        lam = par; return (lambda p: np.exp(-lam*p)), (lambda p: -lam*np.exp(-lam*p)), 0.0
    if kind == 'cos':
        f, th = par; return (lambda p: 1 + np.cos(p/f)), (lambda p: -np.sin(p/f)/f), f*th
    if kind == 'quad':
        ph = par; return (lambda p: 0.5*p*p), (lambda p: p), ph
    if kind == 'cliff':     # plateau with slope lam and a cliff at phi_c (Q6)
        lam, pc = par; return (lambda p: np.exp(-lam*p) - np.exp((p - pc)/0.2)), (lambda p: -lam*np.exp(-lam*p) - np.exp((p - pc)/0.2)/0.2), 0.0
    raise ValueError

def thaw(kind, par, Om_phi0=0.685, Ri=1e7, n_extra=0.35, sign=+1):
    V, Vp, phi0 = pot(kind, par)
    def H2(n, phi, p): return (Ri*np.exp(-3*n) + V(phi))/(3 - 0.5*p*p)
    def rhs(n, y):
        phi, p = y; h2 = H2(n, phi, p); rm = Ri*np.exp(-3*n)
        return [p, -(3 - (rm + h2*p*p)/(2*h2))*p - Vp(phi)/h2]
    h2i = H2(0, phi0, 0); p0 = -(2/9)*Vp(phi0)/h2i
    def omphi(n, y): return 1 - Ri*np.exp(-3*n)/(3*H2(n, y[0], y[1]))
    ev = lambda n, y: omphi(n, y) - Om_phi0
    ev.direction = 1; ev.terminal = True
    Vi = V(phi0)
    ev2 = lambda n, y: V(y[0]) - 1e-3*Vi      # field reached the bottom before dark-energy domination: not a thawing dark energy
    ev2.terminal = True
    s1 = solve_ivp(rhs, [0, 40], [phi0, p0], method='DOP853', rtol=1e-11, atol=1e-14, dense_output=True, events=[ev, ev2])
    if len(s1.t_events[0]) == 0: return None
    n0 = s1.t_events[0][0]
    s2 = solve_ivp(rhs, [n0, n0 + n_extra], s1.y[:, -1], method='DOP853', rtol=1e-11, atol=1e-14, dense_output=True)
    class _S:
        def sol(self, n):
            n = np.asarray(n, float)
            return np.where(n <= n0, s1.sol(np.minimum(n, n0)), s2.sol(np.clip(n, n0, n0 + n_extra)))
    sol = _S()
    def w_of_a(a):
        n = n0 + np.log(a); phi, p = sol.sol(n); h2 = H2(n, phi, p)
        return (0.5*h2*p*p - V(phi))/(0.5*h2*p*p + V(phi))
    def rho_ratio(a):
        n = n0 + np.log(a); phi, p = sol.sol(n); h2 = H2(n, phi, p)
        phi1, p1 = sol.sol(n0); h21 = H2(n0, phi1, p1)
        return (0.5*h2*p*p + V(phi))/(0.5*h21*p1*p1 + V(phi1))
    return dict(w=w_of_a, f=rho_ratio, n0=n0, sol=sol, V=V, H2=H2, Ri=Ri)

def cpl_local(T):
    w0 = float(T['w'](1.0)); e = 1e-4
    wa = -float((T['w'](1 + e) - T['w'](1 - e))/(2*e))
    return w0, wa

def cpl_lsq(T, amin=1/3):
    a = np.linspace(amin, 1, 400); w = T['w'](a)
    A = np.vstack([np.ones_like(a), 1 - a]).T
    c, *_ = np.linalg.lstsq(A, w, rcond=None)
    return float(c[0]), float(c[1])

def scherrer_sen(lam, Om=0.685):
    s = np.sqrt(Om)
    return -1 + (lam**2/3)*(1/s - (1/Om - 1)*np.arctanh(s))**2

# ---------------- cosmology for the DESI comparison ----------------
OG = 2.4729e-5; NEFF = 3.044; ONU_REL = 0.2271*NEFF*OG; ONU_M = 0.06/93.14; A_NR = (ONU_REL/3)/ONU_M
CKM = 299792.458
def nu_massive(a): return (ONU_REL/3)*a**-4*np.sqrt(1 + (a/A_NR)**2)
def E2h2(a, obc, ob, h, fde):
    base = obc*a**-3 + (OG + (2/3)*ONU_REL)*a**-4 + nu_massive(a)
    ode = h*h - (obc + OG + (2/3)*ONU_REL + nu_massive(1.0))
    return base + ode*fde(a), ode/(h*h)
_x, _w = np.polynomial.legendre.leggauss(96)
def gl(fun, lo, hi, nseg=1):
    edges = np.linspace(lo, hi, nseg + 1); tot = 0.0
    for a_, b_ in zip(edges[:-1], edges[1:]):
        x = 0.5*(b_ - a_)*_x + 0.5*(b_ + a_); tot += 0.5*(b_ - a_)*np.sum(_w*fun(x))
    return tot
def DM(z, obc, ob, h, fde):   # Mpc
    fun = lambda u: np.exp(u)/np.sqrt(E2h2(np.exp(-u), obc, ob, h, fde)[0])   # dz = e^u du, u = ln(1+z)
    return CKM/100*gl(fun, 0, np.log(1 + z), nseg=max(1, int(np.log(1 + z)*3) + 1))
def DH(z, obc, ob, h, fde): return CKM/100/np.sqrt(E2h2(1/(1 + z), obc, ob, h, fde)[0])
def rd_fit(obc, ob): return 147.05*(ob/0.02236)**-0.13*(obc/0.1432)**-0.23*(NEFF/3.04)**-0.1
def zstar(obc, ob):
    om = obc
    g1 = 0.0783*ob**-0.238/(1 + 39.5*ob**0.763); g2 = 0.560/(1 + 21.1*ob**1.81)
    return 1048*(1 + 0.00124*ob**-0.738)*(1 + g1*om**g2)
def rstar(obc, ob, h, fde):
    zs = zstar(obc, ob)
    def fun(u):   # u = ln a ;  dr = c_s da/(a^2 H) = c_s e^{-u} du / H
        a = np.exp(u); R = 0.75*ob/OG*a
        return CKM/100/np.sqrt(3*(1 + R))/a/np.sqrt(E2h2(a, obc, ob, h, fde)[0])
    return gl(fun, np.log(1e-9), np.log(1/(1 + zs)), nseg=12), zs
KAPPA = [1.0]
def theta_star(obc, ob, h, fde):
    rs, zs = rstar(obc, ob, h, fde)
    return KAPPA[0]*rs/DM(zs, obc, ob, h, fde)

f_lcdm = lambda a: np.ones_like(np.asarray(a, float))
def f_cpl(w0, wa): return lambda a: np.asarray(a, float)**(-3*(1 + w0 + wa))*np.exp(-3*wa*(1 - np.asarray(a, float)))

# DESI DR2 BAO, Table IV of 2503.14738 (typed from my reading)
BAO = [("BGS", 0.295, 7.942, 0.075, None, None, None),
       ("LRG1", 0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
       ("LRG2", 0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
       ("LRG3+ELG1", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
       ("ELG2", 1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
       ("QSO", 1.484, 30.512, 0.760, 12.817, 0.516, -0.500),
       ("Lya", 2.330, 38.988, 0.531, 8.632, 0.101, -0.431)]
CMB_MU = np.array([0.01041, 0.02223, 0.14208])
CMB_C = 1e-9*np.array([[0.006621, 0.12444, -1.1929], [0.12444, 21.344, -94.001], [-1.1929, -94.001, 1488.4]])
CMB_L = np.linalg.cholesky(np.linalg.inv(CMB_C))   # residual = L^T (x - mu)

def bao_res(obc, ob, h, fde):
    rd = rd_fit(obc, ob); res = []
    for name, z, m1, s1, m2, s2, r in BAO:
        dm = DM(z, obc, ob, h, fde)/rd; dh = DH(z, obc, ob, h, fde)/rd
        if m2 is None:
            dv = (z*dm*dm*dh)**(1/3); res.append((dv - m1)/s1)
        else:
            x = (dm - m1)/s1; y = (dh - m2)/s2
            res += [x, (y - r*x)/np.sqrt(1 - r*r)]
    return np.array(res)
def cmb_res(obc, ob, h, fde):
    d = np.array([theta_star(obc, ob, h, fde), ob, obc]) - CMB_MU
    return CMB_L.T @ d

def fit(model, with_cmb=True, fixed=None):
    """model: 'lcdm', 'cpl', 'thaw' (exponential, lambda free or fixed)."""
    def unpack(p):
        obc, h, ob = p[0], p[1], p[2]
        if model == 'lcdm': fde = f_lcdm
        elif model == 'cpl':
            w0, wa = (p[3], p[4]) if fixed is None else fixed; fde = f_cpl(w0, wa)
        elif model == 'thaw':
            lam = p[3] if fixed is None else fixed
            om_phi = 1 - (obc + OG + (2/3)*ONU_REL + nu_massive(1.0))/(h*h)
            T = thaw('exp', lam, Om_phi0=om_phi)
            aa = np.exp(np.linspace(np.log(1e-3), 0, 300)); ff = np.log(T['f'](aa))
            fde = lambda a: np.exp(np.interp(np.log(np.asarray(a, float)), np.log(aa), ff))
        return obc, ob, h, fde
    def res(p):
        obc, ob, h, fde = unpack(p)
        r = bao_res(obc, ob, h, fde)
        if with_cmb: r = np.concatenate([r, cmb_res(obc, ob, h, fde)])
        else: r = np.concatenate([r, [(ob - 0.02218)/0.00055]])   # BBN-like prior on omega_b so that BAO alone is defined
        return r
    best = None
    starts = [[0.142, 0.68, 0.0222]]
    if model == 'cpl' and fixed is None:
        starts = [[0.142, 0.64, 0.0222, -0.45, -1.7], [0.142, 0.66, 0.0222, -0.7, -1.0], [0.142, 0.68, 0.0222, -1.0, 0.0], [0.142, 0.63, 0.0222, -0.2, -2.5]]
        lo = [0.10, 0.5, 0.019, -3, -3]; hi = [0.19, 0.9, 0.026, 1, 2]
    elif model == 'thaw' and fixed is None:
        starts = [[0.142, 0.67, 0.0222, 0.3], [0.142, 0.66, 0.0222, 1.0]]
        lo = [0.10, 0.5, 0.019, 0.0]; hi = [0.19, 0.9, 0.026, 2.5]
    else:
        lo = [0.10, 0.5, 0.019]; hi = [0.19, 0.9, 0.026]
    for s in starts:
        r = least_squares(res, s, bounds=(lo, hi), x_scale=[0.01, 0.01, 0.001] + [0.1]*(len(s) - 3), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if best is None or r.cost < best.cost: best = r
    obc, ob, h, fde = unpack(best.x)
    out = dict(model=model, fixed=fixed, chi2=float(2*best.cost), params=best.x.tolist(),
               Omega_m=float((obc + ONU_M)/h**2), H0=float(100*h))
    return out

if __name__ == "__main__":
    out = {}
    # ---- 1. thawing line for three potentials ----
    rows = []
    for lam in [0.2, 0.255, 0.3, 0.4, 0.5, 0.582, 0.6, 0.67, 0.7, 0.8, 1.0, 1.2, 1.4]:
        T = thaw('exp', lam); w0, wa = cpl_local(T); w0f, waf = cpl_lsq(T)
        rows.append(dict(potential='exp', par=lam, w0_local=w0, wa_local=wa, ratio_local=wa/(1 + w0), w0_lsq=w0f, wa_lsq=waf, ratio_lsq=waf/(1 + w0f),
                         w0_scherrer_sen=float(scherrer_sen(lam)), w_min_to_today=float(np.min(T['w'](np.linspace(0.01, 1, 500))))))
    for f in [1.0, 2.0]:
        for th in [0.3, 0.6, 1.0, 1.5, 2.0, 2.5]:
            T = thaw('cos', (f, th));
            if T is None: continue
            w0, wa = cpl_local(T); w0f, waf = cpl_lsq(T)
            rows.append(dict(potential='cos f=%g' % f, par=th, w0_local=w0, wa_local=wa, ratio_local=wa/(1 + w0), w0_lsq=w0f, wa_lsq=waf, ratio_lsq=waf/(1 + w0f)))
    for ph in [2.0, 3.0, 4.0, 6.0, 8.0]:
        T = thaw('quad', ph)
        if T is None: continue
        w0, wa = cpl_local(T); w0f, waf = cpl_lsq(T)
        rows.append(dict(potential='quad', par=ph, w0_local=w0, wa_local=wa, ratio_local=wa/(1 + w0), w0_lsq=w0f, wa_lsq=waf, ratio_lsq=waf/(1 + w0f)))
    out['thawing_line'] = rows
    for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    # which lambda gives the quoted w0 ends (root finding on my own solver: this is a calibration, stated)
    q = {}
    for w0t, wat, cde in [(-0.9904, -0.0127, 0.5), (-0.9330, -0.0930, 1.4)]:
        lam = brentq(lambda l: cpl_local(thaw('exp', l))[0] - w0t, 0.05, 2.0)
        T = thaw('exp', lam)
        q[str(w0t)] = dict(lambda_needed=lam, ratio_to_c_de=lam/cde, wa_local=cpl_local(T)[1], wa_lsq=cpl_lsq(T)[1], wa_quoted=wat, quoted_ratio=wat/(1 + w0t))
    out['quoted_ends'] = q; print(q)

    # ---- 2. Gaussian distance in the (w0, wa) plane ----
    desi = {"DESI+CMB": dict(w0=-0.42, s0=0.21, wa=-1.75, sa=0.58, sp=0.043, zp=0.53, dchi2=-12.5, sig=3.1),
            "DESI+CMB+Pantheon+": dict(w0=-0.838, s0=0.055, wa=-0.62, sa=0.205, sp=None, zp=None, dchi2=-10.7, sig=2.8),
            "DESI+CMB+Union3": dict(w0=-0.667, s0=0.088, wa=-1.09, sa=0.29, sp=None, zp=None, dchi2=-17.4, sig=3.8),
            "DESI+CMB+DESY5": dict(w0=-0.752, s0=0.057, wa=-0.86, sa=0.215, sp=0.024, zp=0.31, dchi2=-21.0, sig=4.2)}
    def chi2g(p, d, rho):
        x = (p[0] - d['w0'])/d['s0']; y = (p[1] - d['wa'])/d['sa']
        return (x*x - 2*rho*x*y + y*y)/(1 - rho*rho)
    from scipy.stats import chi2 as chi2dist, norm
    def nsig(c): return float(norm.isf(chi2dist.sf(c, 2)/2))
    pts = {"LCDM": (-1.0, 0.0), "segment end c_de=0.5": (-0.9904, -0.0127), "segment end c_de=1.4": (-0.9330, -0.0930)}
    G = {}
    for name, d in desi.items():
        e = {}
        if d['sp'] is not None:
            rho = -np.sqrt(1 - (d['sp']/d['s0'])**2)
            e['rho_from_pivot'] = rho; e['zp_implied'] = 1/(1 + rho*d['s0']/d['sa']) - 1
            e['pivot'] = {k: dict(chi2=chi2g(p, d, rho), sigma_2dof=nsig(chi2g(p, d, rho))) for k, p in pts.items()}
        rr = np.linspace(-0.999, 0.5, 30001); cc = np.array([chi2g(pts['LCDM'], d, r) for r in rr]) + d['dchi2']
        sc = np.where(np.sign(cc[:-1]) != np.sign(cc[1:]))[0]
        e['chi2_LCDM_range_over_rho'] = [float(cc.min() - d['dchi2']), float(cc.max() - d['dchi2'])]
        e['calibrated'] = []
        for i in sc:
            rho_c = brentq(lambda r: chi2g(pts['LCDM'], d, r) + d['dchi2'], rr[i], rr[i + 1])
            e['calibrated'].append(dict(rho=rho_c, points={k: dict(chi2=chi2g(p, d, rho_c), sigma_2dof=nsig(chi2g(p, d, rho_c))) for k, p in pts.items()}))
        G[name] = e
    out['gaussian_distance'] = G; print(json.dumps(G, indent=1))
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)

    # ---- 3. direct chi^2: DESI DR2 BAO + compressed CMB prior ----
    # calibration of my theta_* on the Planck 2018 LCDM reference (omega_b 0.02237, omega_c 0.1200, H0 67.36, 100 theta_* = 1.04110)
    th_raw = theta_star(0.02237 + 0.1200, 0.02237, 0.6736, f_lcdm)
    KAPPA[0] = 0.0104110/th_raw
    D = dict(theta_star_raw=th_raw, kappa=KAPPA[0], rd_fit_planck=rd_fit(0.14237, 0.02237), zstar=zstar(0.14237, 0.02237))
    for wc in (True, False):
        tag = 'BAO+CMBprior' if wc else 'BAO+omega_b prior'
        L = fit('lcdm', wc); C = fit('cpl', wc); Tfree = fit('thaw', wc)
        e = dict(lcdm=L, cpl_free=C, thaw_free=Tfree, dchi2_cpl=C['chi2'] - L['chi2'], dchi2_thaw_free=Tfree['chi2'] - L['chi2'], thaw_fixed=[])
        for lam in [0.255, 0.5, 0.67, 1.0, 1.4]:
            t = fit('thaw', wc, fixed=lam); t['dchi2_vs_lcdm'] = t['chi2'] - L['chi2']; e['thaw_fixed'].append(t)
        for nm, p in pts.items():
            t = fit('cpl', wc, fixed=p); e['cpl_fixed ' + nm] = dict(chi2=t['chi2'], dchi2_vs_lcdm=t['chi2'] - L['chi2'])
        D[tag] = e
        print(tag, json.dumps(e, indent=1), flush=True)
    out['direct_chi2'] = D
    # ---- 4. mapping of the thawing model on CPL by fitting distances (F3) ----
    F3 = []
    for lam in [0.255, 0.5, 0.67, 1.0, 1.4]:
        obc, ob, h = 0.1430 - ONU_M, 0.02237, 0.6736
        om_phi = 1 - (obc + OG + (2/3)*ONU_REL + nu_massive(1.0))/(h*h)
        T = thaw('exp', lam, Om_phi0=om_phi)
        aa = np.exp(np.linspace(np.log(1e-3), 0, 300)); ff = np.log(T['f'](aa))
        fde = lambda a: np.exp(np.interp(np.log(np.asarray(a, float)), np.log(aa), ff))
        tgt = np.array([[DM(z, obc, ob, h, fde), DH(z, obc, ob, h, fde)] for _, z, *_r in BAO])
        def r3(p):
            fc = f_cpl(p[0], p[1])
            m = np.array([[DM(z, obc, ob, h, fc), DH(z, obc, ob, h, fc)] for _, z, *_r in BAO])
            return ((m - tgt)/tgt).ravel()*1e3
        s = least_squares(r3, [-0.95, -0.1])
        F3.append(dict(lam=lam, w0_dist=float(s.x[0]), wa_dist=float(s.x[1]), ratio=float(s.x[1]/(1 + s.x[0])), w0_local=cpl_local(T)[0], wa_local=cpl_local(T)[1]))
    out['F3_distance_fit'] = F3; print(F3)
    json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
