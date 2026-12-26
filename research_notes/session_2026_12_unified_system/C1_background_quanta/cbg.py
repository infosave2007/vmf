"""Shared code: the verifier's background solver with a free shape of F, a vectorised mode solver for the quanta, joint fit.

F: contraction F=C exp(2b); b is multiplied by a quintic step that is 0 at phi=P and 1 at P-edge (edge=0: V7, jump of b'').
After phi=P, F goes from C to 1 on phi mod P in wst by a step of the given kind, in F or in ln F.
"""
import json, math, os, sys
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"verify_H2_one_action_cycle"))
import vbg
from vbg import MPL, PIV, FRZ, fits, smooth, ramp
from vmod import dN, chi_power, slices
Base = vbg.Uni
HB = lambda E: (E/MPL)**4
MASS = lambda m, E: m*E*E/MPL                     # GeV
AS, NS = 2.1e-9, .965
CACHE = Path(os.environ.get("UNI_SCRATCH", "/tmp"))/"work_c_background"

class UC(Base):
    def __init__(s, edge=0., wst=(0., 4.), skind="quintic", smode="F", dl=0., scaled=False, **kw):
        super().__init__(**kw); s.edge, s.skind, s.smode, s.dl0, s.scaled = edge, skind, smode, dl, scaled
        s.wst = tuple(z*s.q for z in wst) if scaled else tuple(wst); s.SS = smooth(skind)
    def lnF(s, p, dl=0.):
        z = p % s.P; lc = math.log(s.C)
        if z <= s.Fw[0]:
            if s.C == 1 or z >= s.wst[1]: return 0., 0.
            if z <= s.wst[0]: return lc, 0.
            r = ramp(z, *s.wst, s.SS)
            if s.smode == "lnF": return lc*(1-r[0]), -lc*r[1]
            v = s.C+(1-s.C)*r[0]; return math.log(v), (1-s.C)*r[1]/v
        L = (1+dl)*s.L0/2*math.sin(s.w*z)**2; Lp = (1+dl)*s.L0/2*s.w*math.sin(2*s.w*z)
        u = (L/130)**16; g = (1+u)**(-1/16); b, bp = -2*L*g, -2*Lp*g/(1+u)
        if s.edge and z > s.P-s.edge:
            x = (s.P-z)/s.edge; S = x**3*(10-15*x+6*x*x); Sp = -30*x*x*(1-x)**2/s.edge; b, bp = b*S, bp*S+b*Sp
        a = b+lc; r = ramp(z, *s.Fw, s.S); return r[0]*a, r[0]*bp+r[1]*a
vbg.Uni = UC                                      # vbg.tune builds its solver through this name

SHAPES = {
 "V7 edge, step 4 scaled with P (old variant C)": dict(edge=0., wst=(0., 4.), scaled=True),
 "S1 edge 2, quintic 4 (main)": dict(edge=2., wst=(0., 4.)),
 "edge 1, quintic 4": dict(edge=1., wst=(0., 4.)),
 "edge 2, quintic 2": dict(edge=2., wst=(0., 2.)),
 "edge 2, quintic 3": dict(edge=2., wst=(0., 3.)),
 "edge 2, quintic 6": dict(edge=2., wst=(0., 6.)),
 "edge 2, quintic 8": dict(edge=2., wst=(0., 8.)),
 "edge 2, cubic 4": dict(edge=2., wst=(0., 4.), skind="cubic"),
 "edge 2, septic 4": dict(edge=2., wst=(0., 4.), skind="septic"),
 "edge 2, septic 8": dict(edge=2., wst=(0., 8.), skind="septic"),
 "edge 2, lnF quintic 4": dict(edge=2., wst=(0., 4.), smode="lnF"),
 "edge 2, lnF quintic 8": dict(edge=2., wst=(0., 8.), smode="lnF"),
 "edge 2, quintic from 2 to 6": dict(edge=2., wst=(2., 6.)),
 "edge 2, quintic 12 (stress)": dict(edge=2., wst=(0., 12.)),
 "edge 2, lnF quintic 12 (stress)": dict(edge=2., wst=(0., 12.), smode="lnF")}
MAIN = "S1 edge 2, quintic 4 (main)"

# ---------------------------------------------------------------- quanta
class Track:
    """conformal time, ln a (a=1 at the bounce) and phi mod P from the end of the turnaround through the bounce to phi_max"""
    def __init__(s, U, o, phimax=16.):
        r, b, nb = o["contr"], o["last"], o["n_end"]; P = U.P; sh = P*round(b.y[0, -1]/P-b.y[0, -1] % P/P)
        p = np.linspace(max(r.t[0], r.t[-1]-25), r.t[-1], 40001); lv, n = r.sol(p); n = n-nb; f = np.exp(-lv-n)
        z = np.diff(p)*(f[1:]+4*np.exp(-r.sol((p[1:]+p[:-1])/2)[0]-r.sol((p[1:]+p[:-1])/2)[1]+nb)+f[:-1])/6   # Simpson
        e1 = -np.concatenate([np.cumsum(z[::-1])[::-1], [0.]]); i = int(np.argmax(e1 > -1e7)); p, n, e1 = p[i:], n[i:], e1[i:]
        t = np.linspace(b.t[0], b.t[-1], 4001); y = b.sol(t); f = np.exp(-(y[3]-nb)); e2 = CubicSpline(t, f).antiderivative()(t)
        ph = b.y[0, -1]; v0 = math.sqrt(2*(1+2*U.d0*U.xs-U.V(ph)[0]))
        def h(x, Y):                               # clock: dx=dt sqrt(H^2+v^2/6)
            q, v, c, n, eta = Y; H = math.sin(c)*math.cos(c)/math.sqrt(3); z = math.sqrt(H*H+v*v/6)
            return [v/z, (-3*H*v-U.V(q)[1])/z, U.qd(math.cos(c)**2, v*v)/z, H/z, math.exp(-n)/z]
        ev = lambda x, Y: Y[2]-1.2
        ev.terminal = True
        g = solve_ivp(h, (0, 60), [ph, v0, 0., 0., 0.], method="DOP853", rtol=1e-11, atol=1e-13, events=ev, dense_output=True)
        x = np.linspace(0, g.t[-1], 6001); Y = g.sol(x); n1 = Y[3, -1]
        def f2(N, y):                              # kination: clock N
            w = y[1]*math.exp(-3*N); V, Vp = U.V(y[0]); H = U.H(w*w/2+V); return [w/H, -math.exp(3*N)*Vp/H, math.exp(-N)/H]
        g = solve_ivp(f2, (n1, n1+(phimax-(Y[0, -1]-ph))/2.4), [Y[0, -1], Y[1, -1]*math.exp(3*n1), Y[4, -1]], method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
        x = np.linspace(n1, g.t[-1], 16001); y2 = g.sol(x)
        Y = np.array([np.append(Y[0], y2[0][1:]), 0*np.append(Y[0], y2[0][1:]), 0*np.append(Y[0], y2[0][1:]), np.append(Y[3], x[1:]), np.append(Y[4], y2[2][1:])])
        s.eta = np.concatenate([e1-e1[-1]-e2[-1], (e2-e2[-1])[1:], Y[4][1:]]); s.phi = np.concatenate([p, y[0][1:], Y[0][1:]]); s.n = np.concatenate([n, (y[3]-nb)[1:], Y[3][1:]])
        s.sphi, s.sn = CubicSpline(s.eta, s.phi), CubicSpline(s.eta, s.n); s.aH = s.sn(s.eta, 1); s.dphi = s.sphi(s.eta, 1)
def numbers(U, tr, ks, cases, D=100., res=.04, late=300., tensor=False):
    """occupation of canonical quanta after the step. cases: list of (dl, C) with the shape of U. Symplectic split step: squeeze, rotation, squeeze."""
    ks = np.asarray(ks); out = np.zeros((len(cases), len(ks))); keep = U.C
    # ln F for a given C is ln F_1 plus the step part; computed on the track once per case
    lf = []
    for dl, C in cases:
        U.C = C; lf.append(np.zeros((2, len(tr.phi))) if tensor else np.array([U.lnF(p, dl) for p in tr.phi]).T)
    U.C = keep; G = [tr.aH+l[1]*tr.dphi/2 for l in lf]; gm = np.max(np.abs(G+[tr.aH]), axis=0); rest = np.maximum.accumulate(gm[::-1])[::-1]   # largest later rate: beyond it the number is conserved, also inside the step
    LZ = [CubicSpline(tr.eta, tr.n+l[0]/2) for l in lf] if not tensor else [CubicSpline(tr.eta, tr.n)]*len(cases)
    cum = np.concatenate([[0], np.cumsum(np.diff(tr.eta)*(gm[1:]+gm[:-1])/2)])
    # bands of k with one grid each; steps equally spaced in int(k_max + gm*3) d eta
    bands = np.array_split(np.argsort(ks), max(1, len(ks)//5))
    for idx in bands:
        k = ks[idx]; w = np.where(k[0] < D*gm)[0]; i0 = max(w[0]-1, 0); late_ok = np.where((k[0] > late*rest) & (tr.eta > 0))[0]; i1 = late_ok[0] if len(late_ok) else len(tr.eta)-1
        if not len(late_ok): raise ValueError("track too short for k=%g" % k[0])
        c = k[-1]*tr.eta+3*cum; ng = int((c[i1]-c[i0])/res)+2; eg = np.interp(np.linspace(c[i0], c[i1], 2*ng+1), c[i0:i1+1], tr.eta[i0:i1+1])
        d = np.diff(eg[::2])[:, None]; cs, sn = np.cos(k*d), np.sin(k*d); LL = np.array([z(eg) for z in LZ]); sq = np.exp(np.diff(LL, axis=1))   # cases, 2ng
        u = np.ones((len(cases), len(k)), complex); v = -1j*u
        # start: canonical vacuum u=1, u'=-i k with u'=v+(z'/z)u (v in units of k)
        g0 = np.array([z(eg[0], 1) for z in LZ])[:, None]/k; v = v-g0*u
        for i in range(ng):
            a = sq[:, 2*i, None]; b = sq[:, 2*i+1, None]; u, v = u*a, v/a; u, v = u*cs[i]+v*sn[i], v*cs[i]-u*sn[i]; u, v = u*b, v/b
        g1 = np.array([z(eg[-1], 1) for z in LZ])[:, None]/k; out[:, idx] = (np.abs(u)**2+np.abs(v+g1*u)**2)/4-.5
    return out
KS = 10.**np.arange(-3, 1.5001, .05)
def charge(n, ks=KS):
    d = ks**4*n/2/math.pi**2; return float(np.trapezoid(d, np.log(ks))), d
def reference_track(P=43.6, st=None, **shape):
    """contraction and bounce do not depend on m, alpha, B; any closing point with this P gives the track"""
    st = st or fits()["pd_dovekie_d1"]; hb = HB(2.2e16)
    U, I = vbg.tune(st, chi0=.5, m=1e-13, al=1e-8, R0=2*hb*math.exp((43.64-P)*FRZ/40/1.2247), P=P, C=249., fitm=False, **shape)
    o = U.cyc(I["phase"], .5); return U, I, o, Track(U, o)
