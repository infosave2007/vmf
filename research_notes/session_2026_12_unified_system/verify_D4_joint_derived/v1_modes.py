"""V1. Scatter of chi_0 with a mass of delta from relic neutrinos, own covariance equation. V3. Shift of chi from a helicity asymmetry of relic neutrinos.
Variables u=sqrt(a^3 f) x, p=Pi/sqrt(a^3 f), f=F/F_release, x=chi sqrt(F_release); time in 1/H_0, clock phi, k physical at the release.
Suu'=2(Sup+g Suu), Sup'=Spp-w^2 Suu, Spp'=-2(w^2 Sup+g Spp), g=3H/2+f'/2f, w^2=k^2/a^2+mu^2(a)."""
from bgd import *
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import gamma as Gf
MPL = 2.435e18; HC3 = (1.97327e-14)**3; H100 = 2.1332e-42; UNIT = 2.2e16**2/MPL; NB = 2.5e-7; P0 = 5.3e-4   # GeV; GeV^3 cm^3; baryons per cm^3; mean momentum of relic neutrinos in eV
MI = (0., 8.6e-3, 5.0e-2); s12, s23, s13 = .307, .546, .022
W = dict(e=((1-s12)*(1-s13), s12*(1-s13), s13), mu=(.0818, .3842, .5340), tau=(.2404, .3156, .4440))    # |U_ai|^2 (phase 3.4 for mu and tau)
beta = lambda x: math.sqrt(1-4*x*x)
def y_of(m, al, M): return math.sqrt(8*math.pi*al/beta(M/(m*UNIT)))
_q = {}
def quench(x2):
    """vacuum of u''+(s^6+x2)u=0 carried from s=9 to s=0"""
    if x2 < 1e-9: x2 = 0.
    if x2 not in _q:
        s0 = 9.; w0 = math.sqrt(s0**6+x2); r = 3*s0**5/w0**2/2; f = lambda t, y: [2*y[1], y[2]-((s0-t)**6+x2)*y[0], -2*((s0-t)**6+x2)*y[1]]
        _q[x2] = solve_ivp(f, (0, s0), [1/2/w0, r/2/w0, w0/2+r*r/2/w0], method="DOP853", rtol=1e-10, atol=1e-14).y[:, -1]
    return _q[x2]
def exact():
    """closed form at x=0: Hankel function of order 1/8"""
    nu = 1/8; A = math.pi/16; sn = math.sin(math.pi*nu); return A*((1/8)**(-nu)/Gf(1-nu)/sn)**2, A*((1/8)**nu/Gf(1+nu))**2*(1+(math.cos(math.pi*nu)/sn)**2)
XS = np.geomspace(1e-3, 20, 60); FS = None
def fac(x):
    global FS
    if FS is None: FS = np.array([(lambda q: z*q[0]+q[2]/z)(quench(z*z)) for z in XS])
    q = quench(0.); return q[0]*x+q[2]/x if x < XS[0] else 1. if x > XS[-1] else math.exp(np.interp(math.log(x), np.log(XS), np.log(FS)))
PH = (.96, .987, 1.013, 1.04)          # phase averaging; the fast runs use two points
class Modes:
    def __init__(s, d):
        s.d = d; s.n, s.H = d["n"], d["H"]; s.l = d["lF"]-d["lF"][0]; s.g = 1.5*s.H+d["lFp"]*d["v"]/2; s.sp = CubicSpline(d["p"], np.array([np.log(d["v"]), s.n, s.g, s.l]).T); s.rate = np.maximum.accumulate(np.maximum(abs(s.H), abs(s.g))); s.m0 = d["m"]/d["H0"]; s.wn = (10*s.m0*(d["v"][0]/d["Wphi"])**3)**.25; s.end = s.l[-1]+3*s.n[-1]
        s.pre = d["hb"]*d["H0"]**2*math.exp(-d["lF"][0])/2/math.pi**2
    def mass(s, n, mu2):
        """mu2 at the release; n_nu <m/E>, heaviest state for the turn to relativistic motion"""
        a = np.exp(n); q = P0*math.exp(-s.d["dN"])/MI[2]; return mu2*a**-3*np.sqrt((1+q*q)/(1+(q/a)**2))
    def power(s, k, mu2):
        w2 = k*k*np.exp(-2*s.n)+s.mass(s.n, mu2); w = np.sqrt(w2); ok = w > 120*s.rate; x = math.sqrt(k*k+mu2)/s.wn; f = 1.
        if ok[0]:
            i = len(w)-1 if ok.all() else int(np.argmin(ok))-1; i = max(i, 0); f = fac(x); S = [1/2/w[i], -s.g[i]/2/w[i], w[i]/2+s.g[i]**2/2/w[i]]
            if i >= len(w)-2: return s.pre*k**3*f*S[0]*math.exp(-s.end)
        else: i = 0; q = quench(x*x); S = [q[0]/s.wn, q[1], q[2]*s.wn]
        P = s.d["p"]
        def rhs(p, y): lv, n, g, l = s.sp(p); v = math.exp(lv); ww = k*k*math.exp(-2*n)+s.mass(n, mu2); a, b, c = y; return [2*(b+g*a)/v, (c-ww*a)/v, -2*(ww*b+g*c)/v]
        r = solve_ivp(rhs, (P[i], P[-1]), S, method="LSODA", rtol=1e-8, atol=[abs(S[0])*1e-11, math.sqrt(S[0]*S[2])*1e-11, S[2]*1e-11]); return s.pre*k**3*f*r.y[0, -1]*math.exp(-s.end)
    def scatter(s, mu, full=False):
        K = np.concatenate([np.geomspace(1.5e-3, 1, 14)[:-1], np.geomspace(1, 60, 26), np.geomspace(60, s.d["k2"], 26)[1:]]); mu2 = mu*mu; P = np.array([np.mean([s.power(k*z, mu2) for z in (PH if .7 < k < max(60., 6*mu) else (1.,))]) for k in K]); t = math.sqrt(np.trapezoid(P, np.log(K)))/.5; return (t, K, P) if full else t
    # ---- neutrinos
    def mu2_nu(s, al, M, U2, fl):
        """mu^2=2 U^2 y^2/M^2 sum w_i m_i n_i <m_i/E_i> at the release, in H_0^2"""
        n = 112*HC3*math.exp(-3*s.d["dN"]); q = P0*math.exp(-s.d["dN"]); S = sum(w*mi*1e-9*mi/math.hypot(mi, q) for w, mi in zip(W[fl], MI) if mi); return 2*U2*y_of(s.d["m"], al, M)**2/M**2*n*S/(s.d["h"]*H100)**2
    def shift(s, al, M, U2, fl, dn=NB):
        """chi at the bounce in units of chi_0=0.5 from a^3 J=U^2 sum w_i dn v_i, dn = helicity asymmetry per state today, per cm^3"""
        d = s.d; mu2 = s.mu2_nu(al, M, U2, fl); q = P0*math.exp(-d["dN"]); N = dn*HC3*math.exp(-3*d["dN"]); c = y_of(d["m"], al, M)/M/MPL*U2*N/(d["h"]*H100)
        def dJ(n, H): a = math.exp(n); return -H*sum(w*(q/a)*mi*mi/((q/a)**2+mi*mi)**1.5 for w, mi in zip(W[fl], MI) if mi)     # d(sum w v)/d(H_0 t)
        def rhs(p, y): lv, n, g, l = s.sp(p); v = math.exp(lv); H = float(np.interp(p, d["p"], s.H)); Mk = math.exp(3*n+l); return [y[1]/Mk/v, (-s.mass(n, mu2)*Mk*y[0]+math.exp(l/2)*dJ(n, H))/v]
        r = solve_ivp(rhs, (d["p"][0], d["p"][-1]), [0., 0.], method="LSODA", rtol=1e-8, atol=1e-13, max_step=.02); return c*r.y[0, -1]*math.exp(-d["lF"][0]/2)/.5, math.sqrt(mu2)
