"""Q5. Residual channels below 2 M_N, noise limits, coupling to light neutrinos from exact mass matrices, constant source, mass of delta from relic neutrinos."""
from dlib import *
import mpmath as mp_
from d6_potential import joint
from scipy.integrate import quad, solve_ivp
from math import exp, log, sqrt
mp_.mp.dps = 60; out = {}
AEM, GF = 1/137.036, 1.1664e-5
# ---- light state from the mass matrix: singular values, Takagi; matrix(M+i x)
def light(Mx): return mp_.sqrt(abs(min(mp_.eighe(Mx.H*Mx)[0], key=abs)))
def test(kind, U, M=mp_.mpf(1)):
    """returns m_nu, |d m_light/d(y delta)| in the complex sense, curvature of |m_light| in y delta; M=1"""
    U = mp_.mpf(U); mD = U*M; mus = mp_.mpf("1e-3")*M
    if kind == "type I": mat = lambda x: mp_.matrix([[0, mD], [mD, M+1j*x]])                                       # one Majorana N, coupling along M
    if kind == "inverse": mat = lambda x: mp_.matrix([[0, mD, 0], [mD, 0, M+1j*x], [0, M+1j*x, mus]])              # Dirac N, small Majorana mass mu of N_L
    if kind == "cancelled pair, coupling along M": mat = lambda x: mp_.matrix([[0, mD, 1j*mD], [mD, M+1j*x, 0], [1j*mD, 0, M+1j*x]])
    if kind == "cancelled pair, coupling to N1 only": mat = lambda x: mp_.matrix([[0, mD, 1j*mD], [mD, M+1j*x, 0], [1j*mD, 0, M]])
    if kind == "D channel, type I": mat = lambda x: mp_.matrix([[0, mD*mp_.expj(-x/2)], [mD*mp_.expj(-x/2), M*mp_.expj(0)]])   # derivative coupling rotated into phases
    n = mat(0).rows; d = lambda x: mp_.det(mat(x)); minor = lambda x: mp_.det(mat(x)[1:n, 1:n]); mc = lambda x: d(x)/minor(x)       # light mass with its phase to leading order in U^2
    h = mp_.mpf("1e-15"); return dict(kind=kind, U2=float(U*U), m_light_over_M=float(light(mat(0))), coupling_over_y=float(abs((mc(h)-mc(-h))/(2*h))) if kind[0] != "D" else 0., curvature_of_abs_m_over_m=float((light(mat(mp_.mpf("1e-3")))/light(mat(0))-1)*2/mp_.mpf("1e-6")) if light(mat(0)) > 1e-20 else None)
out["light_coupling"] = [test(k, U) for k in ("type I", "inverse", "cancelled pair, coupling along M", "cancelled pair, coupling to N1 only", "D channel, type I") for U in ("1e-3", "1e-4")]
for r in out["light_coupling"]: print(r)
# ---- four massless bodies: mean of (p1.p2)(p3.p4)/m^4, flat phase space
rng = np.random.default_rng(1); N = 200000; q = rng.random((N, 4, 4)); c = 2*q[..., 0]-1; ph = 2*PI*q[..., 1]; e = -np.log(q[..., 2]*q[..., 3]); sn = np.sqrt(1-c*c); p = np.stack([e, e*sn*np.cos(ph), e*sn*np.sin(ph), e*c], -1); Q = p.sum(1); Ms = np.sqrt(Q[:, 0]**2-(Q[:, 1:]**2).sum(1)); b = -Q[:, 1:]/Ms[:, None]; g = Q[:, 0]/Ms; bq = np.einsum("ij,ikj->ik", b, p[..., 1:]); P = np.concatenate([(g[:, None]*p[..., 0]+bq)[..., None], p[..., 1:]+b[:, None, :]*(p[..., 0]+bq/(1+g)[:, None])[..., None]], -1)/Ms[:, None, None]
dot = lambda a, b: a[:, 0]*b[:, 0]-(a[:, 1:]*b[:, 1:]).sum(1); avg = float((dot(P[:, 0], P[:, 1])*dot(P[:, 2], P[:, 3])).mean()); PH4 = (2*PI)**-8*(PI/2)**3/12
def G4(m, M, y, U2, nch=10): return nch*(y*U2/M)**2*GF**2/2*128*avg*m**4*PH4*m**4/2/m
def rates(m, M, al, U2, mnu=5e-11, T=1e-13, aligned=True):
    """all in GeV; m=m(phi); alpha=Gamma/m at M_N=0; Dirac N"""
    y = yuk(al); r = dict(NN=al*m*beta(m, M), nuN=al*m*U2*max(1-M*M/m/m, 0)**2, nunu_aligned=2*al*m*(mnu/M)**2, nunu_worst=al*m*U2**2, offshell_4f=G4(m, M, y, U2), photons_upper=(AEM*y*U2/PI/M)**2*m**3/64/PI, gravitons=(y/384/PI**2/M)**2*m**7/4/PI/MP**4)
    pm = max(M*M-m*m, 0)/2/m; r["ln_nu_absorption_factor"] = -pm/T if m < M else 0.; return r
out["four_body"] = dict(mean_p1p2_p3p4=avg, phase_space=PH4)
# ---- points of the rectangle, points of the switch-off
rows = []; H00 = 1.44e-42
for mc, al, U2 in ((1e-14, 2.4e-23, 1e-7), (1e-14, 2e-20, 1e-7), (3.6e-14, 1e-21, 1e-9), (1.3e-13, 1.85e-24, 1e-11), (1.3e-13, 1.85e-21, 1e-11), (1.3e-13, 3e-19, 1e-11)):
    J = joint(mc, al, "pd_d1"); J.noise_setup(); T = J.T*J.H0*UNIT; m0 = MGEV(mc); M = m0/4; Hw = J.H0*UNIT*.0065; tab = {}
    for z in (1., .51, .49, .26, .24, .1, 1e-3, T/m0): r = rates(z*m0, M, al, U2, T=T); tab["%.3g" % z] = {k: v/Hw if k != "ln_nu_absorption_factor" else v for k, v in r.items()}
    vac = J.spread("closed"); am = J.amax(); w = dict(aligned=2*al*(5e-11/M)**2, worst=al*U2**2); sp = {k: J.spread("m", al=v)["total"] for k, v in w.items()}
    # constant source J: canonical force on delta after the release, starting at rest at 31.5
    Mo = J.mod(); 
    qs = np.concatenate([np.linspace(J.pr, J.pr+.5, 3000), np.linspace(J.pr+.5, J.pb, 6000)[1:]]); bb = np.array([J.bg(q) for q in qs]); L = np.array([Mo.lnF(q)[0] for q in qs]); nn = bb[:, 2]-(J.nr-J.nb)
    f1 = np.exp(3*nn+L/2-bb[:, 0]); I1 = np.concatenate([[0], np.cumsum((f1[1:]+f1[:-1])/2*np.diff(qs))]); f2 = I1*np.exp(-3*nn-L-bb[:, 0]); D = float(np.trapezoid(f2, qs))     # chi shift per unit J, code units
    lnF = Mo.lnF(J.pr)[0]; Jm = .025/D                                                              # in M_Pl m^2 with m in code units: force = d^2 delta/dt^2
    JG = Jm*MP*UNIT**2; y = yuk(al); tad = y*M**3/4/PI**2
    # relic neutrinos: V=n m_nu(delta): mass^2=-c n m_nu y^2/M^2
    nnu = 112*(1.973e-14)**3*exp(-3*(J.nr-J.N0)); mu2 = nnu*6e-11*y*y/M**2; tach = -sqrt(mu2)/(J.H0*UNIT)
    rows.append(dict(m=mc, m_GeV=m0, alpha=al, U2=U2, M_N=M, T_release_GeV=T, rate_over_H=tab, vacuum_scatter=vac["vac"], alpha_res_max=am, U2_max_worst_mixing=sqrt(am/al) if am else None, scatter_with_nunu=sp, constant_source_max_GeV3=JG, sin_CP_phase_max=JG/tad, lnF_release=lnF, tachyon_mu_over_H0_type_I=tach, tachyon_inverse=tach*sqrt(2), allowed_fraction_of_m_nu_from_N=(.01/tach)**2)); print(json.dumps(slim(rows[-1])), flush=True); save("d7_channels.json", dict(out, points=rows))
out["points"] = rows; save("d7_channels.json", out)
