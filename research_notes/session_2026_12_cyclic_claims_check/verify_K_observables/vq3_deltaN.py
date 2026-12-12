# Verifier, Q3: delta N non-Gaussianity for conversion in a contracting kinetic phase.
# Own model (different from the builder): canonical fields (phi, chi), GR, M_Pl = 1, conversion by
#   (a) reflection off a planar repulsive wall V_r F(d), d = (phi - phi_w) cos(gamma) + chi sin(gamma), F = 1/d^2 (Wa), 1/sinh^2 d (Wb), exp(-d/w) (Wc, null test)
#   (b) scattering off a Gaussian hill, with the tail of an ekpyrotic potential of steepness c still present (map over (c, impact parameter)).
# Independent variable x = ln|H| (monotonic in contraction).  ' = d/dN.
#   dphi/dx = -phi'/eps, dphi'/dx = ((3 - eps) phi' + V_phi e^{-2x})/eps, dN/dx = -1/eps, eps = (phi'^2 + chi'^2)/2.
# zeta = delta N from the initial flat slice (same N, same H, chi shifted) to the final slice of constant H.  f_NL = (5/6) N_ss/N_s^2.
import json, sys, numpy as np
from scipy.integrate import solve_ivp
from multiprocessing import Pool
S6 = np.sqrt(6.0)

def make_wall(kind, gam, Vr, phw, w=0.2):
    cg, sg = np.cos(gam), np.sin(gam)
    def V(phi, chi):
        d = (phi - phw)*cg + chi*sg
        if kind == 'Wa': f, fp = 1/d**2, -2/d**3
        elif kind == 'Wb': f, fp = 1/np.sinh(d)**2, -2*np.cosh(d)/np.sinh(d)**3
        elif kind == 'Wc': f = np.exp(-d/w); fp = -f/w
        elif kind == 'Wd': f = np.exp(-d/0.2) + np.exp(-(d + 0.5)/0.1); fp = -np.exp(-d/0.2)/0.2 - np.exp(-(d + 0.5)/0.1)/0.1
        elif kind == 'We': f = np.exp(-d/0.2)/(1 + d*d); fp = -f/0.2 - 2*d*f/(1 + d*d)
        return Vr*f, Vr*fp*cg, Vr*fp*sg
    return V

def make_hill(c, Vr, phw, chw, w, V0, phe, q):
    def V(phi, chi):
        g = Vr*np.exp(-((phi - phw)**2 + (chi - chw)**2)/(2*w*w))
        # ekpyrotic exponential (field moves to smaller phi), switched off below phi_e
        L = np.logaddexp(0.0, -(c + q)*(phi - phe))
        ve = -V0*np.exp(-c*phi - L)
        sig = np.exp(-(c + q)*(phi - phe) - L)        # = e^{-(c+q)(phi-phe)}/(1+...)
        dve = ve*(-c + (c + q)*sig)
        return g + ve, -g*(phi - phw)/(w*w) + dve, -g*(chi - chw)/(w*w)
    return V

def rhs(x, y, V):
    phi, chi, p, r, N = y
    eps = 0.5*(p*p + r*r)
    v, vp, vc = V(phi, chi); e = np.exp(-2*x)
    return [-p/eps, -r/eps, ((3 - eps)*p + vp*e)/eps, ((3 - eps)*r + vc*e)/eps, -1/eps]

def run(V, chi0, xf, rtol=1e-12, dense=False, eps0=None, phi0=0.0):
    v0 = V(phi0, chi0)[0]
    eps = 3 - v0                      # constraint at x = 0 (|H| = 1)
    y0 = [phi0, chi0, np.sqrt(2*eps), 0.0, 0.0]
    s = solve_ivp(rhs, [0, xf], y0, args=(V,), method='DOP853', rtol=rtol, atol=1e-15, dense_output=dense)
    return s

def base_info(V, xf_max, chi0=0.0, phi0=0.0):
    s = run(V, chi0, xf_max, rtol=1e-10, dense=True, phi0=phi0)
    if s.status != 0: return None
    xs = np.linspace(0, xf_max, 40001); Y = s.sol(xs)
    ang = np.arctan2(Y[3], Y[2]); A = ang[-1]
    if abs(A) < 1e-6: return dict(A=float(A), x10=np.nan, x90=np.nan, xc=float(xs[-1])/2, dur=np.nan)
    fr = ang/A
    i10 = np.argmax(fr > 0.1); i90 = np.argmax(fr > 0.9)
    vv = np.array([V(a, b)[0] for a, b in zip(Y[0], Y[1])])*np.exp(-2*xs)
    # potential fraction (3 - eps)/3 peaks at the turn
    ic = np.argmax(np.abs(3 - 0.5*(Y[2]**2 + Y[3]**2)))
    eps_mean = 0.5*np.mean(Y[2, i10:i90 + 1]**2 + Y[3, i10:i90 + 1]**2) if i90 > i10 else 3.0
    return dict(A=float(A), x10=float(xs[i10]), x90=float(xs[i90]), xc=float(xs[ic]),
                dur_x=float(xs[i90] - xs[i10]), dur_efolds_aH=float((xs[i90] - xs[i10])*(1 - 1/eps_mean)),
                cons=float(abs(3 - 0.5*(Y[2, -1]**2 + Y[3, -1]**2) - vv[-1])), minpot_frac=float(np.max(np.abs(3 - 0.5*(Y[2]**2 + Y[3]**2)))/3))

def stencil(fun, h):
    f = [fun(k*h) for k in (-2, -1, 0, 1, 2)]
    d1 = (f[0] - 8*f[1] + 8*f[3] - f[4])/(12*h)
    d2 = (-f[0] + 16*f[1] - 30*f[2] + 16*f[3] - f[4])/(12*h*h)
    return d1, d2

def fnl_point(makeV, xf, h=1e-3, rtol=1e-12, phi0=0.0):
    V = makeV()
    def Nof(d):
        s = run(V, d, xf, rtol=rtol, phi0=phi0)
        return s.y[4, -1] if s.status == 0 else np.nan
    Ns, Nss = stencil(Nof, h)
    return Ns, Nss, (5/6)*Nss/Ns**2

# ---------------- Map 1: planar walls in the pure kinetic phase ----------------
DI = 4.0
def wall_job(args):
    kind, gam, lnr = args
    phw = -DI/np.cos(gam)                    # initial normal distance d_i = DI
    F0 = {'Wa': 1/DI**2, 'Wb': 1/np.sinh(DI)**2, 'Wc': np.exp(-DI/0.2), 'Wd': np.exp(-DI/0.2), 'We': np.exp(-DI/0.2)}[kind]
    Vr = 3*np.exp(lnr)/F0                    # V_rep(initial)/(3 H_i^2) = r_i = exp(lnr)
    mk = lambda Vr_=Vr: make_wall(kind, gam, Vr_, phw)
    xmax = DI/(0.8165*np.cos(gam)) + 14
    b = base_info(mk(), xmax)
    if b is None: return dict(kind=kind, gam=gam, lnr=lnr, ok=False)
    xf = min(b['x90'] + 9.0, xmax + 20) if np.isfinite(b.get('x90', np.nan)) else xmax
    out = dict(kind=kind, gam=gam, lnr=lnr, ok=True, **b, xf=xf)
    try:
        Ns, Nss, f = fnl_point(mk, xf, 1e-3)
        out.update(Ns=Ns, Nss=Nss, fNL=f)
        f_h = [fnl_point(mk, xf, hh)[2] for hh in (5e-4, 2e-3)]
        f_tol = fnl_point(mk, xf, 1e-3, rtol=1e-10)[2]
        f_xf = fnl_point(mk, xf + 2.3, 1e-3)[2]
        out.update(fNL_h5e4=f_h[0], fNL_h2e3=f_h[1], fNL_rtol1e10=f_tol, fNL_xf_plus_decade=f_xf)
        # symmetry check: N(delta) = C(u - sqrt6 tan(gamma) delta), u = ln V_r
        def Cof(du):
            s = run(mk(Vr*np.exp(du)), 0.0, xf); return s.y[4, -1]
        C1, C2 = stencil(Cof, 5e-3)
        out.update(Ns_from_symmetry=-S6*np.tan(gam)*C1, fNL_from_symmetry=(5/6)*C2/C1**2 if C1 != 0 else np.nan)
    except Exception as e:
        out.update(ok=False, err=str(e))
    return out

# ---------------- Map 2: Gaussian hill near the end of the ekpyrotic phase, axes (c, impact parameter) ----------------
def hill_job(args):
    c, b_over_w, w, L, hgt = args
    eps = c*c/2; V0 = eps - 3                 # scaling solution at phi = 0, |H| = 1:  V/H^2 = 3 - eps
    dx_ek = 3.0; phe = -2*dx_ek/c             # ekpyrotic phase lasts 3 e-folds of H, then is switched off
    phw = phe - L
    # H when the field reaches the hill: ekpyrotic part x = 3, then kinetic dphi/dx = -0.8165
    xw = dx_ek + L/0.8165
    Vr = hgt*3*np.exp(2*xw)                   # hill height in units of the kinetic energy on arrival
    chw = b_over_w*w
    mk = lambda: make_hill(c, Vr, phw, chw, w, V0, phe, c)
    V = mk()
    # initial data on the ekpyrotic scaling solution: phi' = c
    def runh(chi0, xf, rtol=1e-12, dense=False):
        e0 = 3 - V(0.0, chi0)[0]
        y0 = [0.0, chi0, np.sqrt(2*e0), 0.0, 0.0]
        return solve_ivp(rhs, [0, xf], y0, args=(V,), method='DOP853', rtol=rtol, atol=1e-15, dense_output=dense)
    xmax = xw + 14
    s = runh(0.0, xmax, rtol=1e-10, dense=True)
    out = dict(c=c, b_over_w=b_over_w, w=w, L=L, hgt=hgt, ok=(s.status == 0), hill_over_3H2_initial=float(Vr*np.exp(-(phw**2 + chw**2)/(2*w*w))/3))
    if s.status != 0: return out
    xs = np.linspace(0, xmax, 40001); Y = s.sol(xs)
    ang = np.arctan2(Y[3], Y[2]); A = ang[-1]
    fr = ang/A if abs(A) > 1e-9 else np.zeros_like(ang)
    i10 = np.argmax(fr > 0.1); i90 = np.argmax(fr > 0.9)
    em = 0.5*np.mean(Y[2, i10:i90 + 1]**2 + Y[3, i10:i90 + 1]**2) if i90 > i10 else 3.0
    out.update(A=float(A), dur_x=float(xs[i90] - xs[i10]), dur_efolds_aH=float((xs[i90] - xs[i10])*(1 - 1/em)),
               eps_at_turn=float(0.5*(Y[2, i10]**2 + Y[3, i10]**2)), passed=bool(Y[0, -1] < phw - 2*w))
    xf = xs[i90] + 9.0
    def f_at(h, rtol=1e-12, xf_=xf):
        Ns, Nss = stencil(lambda d: runh(d, xf_, rtol).y[4, -1], h)
        return Ns, Nss, (5/6)*Nss/Ns**2
    try:
        Ns, Nss, f = f_at(1e-3)
        out.update(Ns=Ns, Nss=Nss, fNL=f, fNL_h5e4=f_at(5e-4)[2], fNL_h2e3=f_at(2e-3)[2], fNL_rtol1e10=f_at(1e-3, 1e-10)[2], fNL_xf_plus_decade=f_at(1e-3, xf_=xf + 2.3)[2])
    except Exception as e:
        out.update(ok=False, err=str(e))
    return out

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    res = {}
    gams = list(np.round(np.linspace(0.15, 1.35, 13), 4))
    with Pool(4) as pool:
        if which in ('all', 'walls'):
            # sharp-wall examples (power-law walls cannot keep up with H^2 ~ e^{2x}: the turn is always sharp) and the null test
            res['Wa_sharp'] = pool.map(wall_job, [('Wa', g, l) for g in (0.45, 0.75, 1.05) for l in (np.log(1e-5), np.log(1e-7))])
            res['Wb_sharp'] = pool.map(wall_job, [('Wb', g, l) for g in (0.45, 0.75, 1.05) for l in (np.log(1e-5), np.log(1e-7))])
            res['Wc_null'] = pool.map(wall_job, [('Wc', g, np.log(1e-9)) for g in (0.3, 0.6, 0.9)])
            # steep walls that are not pure exponentials (smooth turns possible).  Changed after declaration: see note in the json.
            for kind, lnrs in (('Wd', list(np.linspace(-34, -10, 13))), ('We', list(np.linspace(-34, -10, 13)))):
                res[kind] = pool.map(wall_job, [(kind, g, l) for g in gams for l in lnrs], chunksize=2)
            res['note'] = ("Declared wall forms Wa = 1/d^2 and Wb = 1/sinh^2 d turned out to give only sharp reflections (kinetic energy grows as e^{2x} while the field moves 0.82 per unit x), "
                           "with N_s at the level of the initial potential fraction. Maps are therefore made for two steep non-exponential walls Wd, We, chosen after seeing this (not tuned to any f_NL target).")
            json.dump(res, open(__file__.replace('.py', '_walls.json'), 'w'), indent=1, default=float)
        if which in ('all', 'hill'):
            cs = [6, 7, 8, 9, 10, 11, 12, 13, 14]
            bs = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0]
            H = {}
            for tag, w, L, hgt in [('w0.15_L0.5_h0.3', 0.15, 0.5, 0.3), ('w0.25_L1_h0.3', 0.25, 1.0, 0.3), ('w0.5_L3_h0.3', 0.5, 3.0, 0.3), ('w0.25_L1_h1.5', 0.25, 1.0, 1.5), ('w0.15_L0.5_h1.5', 0.15, 0.5, 1.5)]:
                H[tag] = pool.map(hill_job, [(c, b, w, L, hgt) for c in cs for b in bs], chunksize=2)
            json.dump(H, open(__file__.replace('.py', '_hill.json'), 'w'), indent=1, default=float)
