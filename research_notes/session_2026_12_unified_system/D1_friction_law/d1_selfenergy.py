"""Q1. Widths from explicit Dirac traces; retarded self-energy from the response of N modes; sweep of m(phi) through 2 M_N with explicit modes."""
from dlib import *
from scipy.integrate import quad
I2 = np.eye(2); s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]; Z = np.zeros((2, 2))
g0 = np.block([[I2, Z], [Z, -I2]]).astype(complex); g = [np.block([[Z, a], [-a, Z]]) for a in s]; g5 = 1j*g0@g[0]@g[1]@g[2]; E4 = np.eye(4)
sl = lambda p: p[0]*g0-sum(p[i+1]*g[i] for i in range(3)); bar = lambda G: g0@G.conj().T@g0
def width(m, m1, m2, G):
    """decay to a fermion (m1) and an antifermion (m2), vertex ubar G v"""
    k = math.sqrt((m*m-(m1+m2)**2)*(m*m-(m1-m2)**2))/2/m; p = [math.hypot(k, m1), 0, 0, k]; q = [math.hypot(k, m2), 0, 0, -k]; G = G(p, q)
    return np.trace((sl(p)+m1*E4)@G@(sl(q)-m2*E4)@bar(G)).real*k/8/PI/m/m
out = {"widths": []}; PL, PR = (E4-g5)/2, (E4+g5)/2
for m, M in ((1., .1), (1., .25), (1., .4), (1., .45), (1., .495)):
    b = beta(m, M); y, f, U = .3, 5., .1
    P = width(m, M, M, lambda p, q: 1j*y*g5); S = width(m, M, M, lambda p, q: y*E4); Dd = width(m, M, M, lambda p, q: sl([p[i]+q[i] for i in range(4)])@g5/f)
    mix = width(m, 0., M, lambda p, q: 1j*y*U*PR); mixD = width(m, 0., M, lambda p, q: U*sl([p[i]+q[i] for i in range(4)])@PL/f)
    out["widths"].append(dict(M=M, P_over_y2_beta_8pi=P/(y*y*m*b/8/PI), S_over_y2_beta3_8pi=S/(y*y*m*b**3/8/PI), D_over_M2_beta_2pif2=Dd/(M*M*m*b/2/PI/f/f), nuN_one_charge_over_formula=mix/(y*y*U*U*m*(1-M*M/m/m)**2/16/PI), D_nuN_over_quarter_of_P_at_y_2M_over_f=mixD/((2*M/f)**2/4*U*U*m*(1-M*M/m/m)**2/16/PI)))
# Majorana: L=-(i y/2) delta Nbar gamma5 N gives the vertex y (two equal contractions) and phase space 1/2, so half of the Dirac width at the same y; y^2=16 pi alpha
out["majorana"] = "Gamma=y^2 m beta/(16 pi) with the factor 1/2 in both N terms; the same alpha needs y larger by sqrt 2"
# --- retarded self-energy: Sigma(W)=y^2 sum 4w/(4w^2-W^2), sum=2 int d3k/(2pi)^3; twice subtracted at W=0
def dSig(W, M, y=1.):                                 # real part below threshold by direct integral of the subtracted sum
    h = lambda k: (lambda w: 4*w/(4*w*w-W*W)-1/w-W*W/4/w**3)(math.hypot(k, M))*k*k/PI**2*y*y; return quad(h, 0, 30*M, limit=400)[0]+quad(h, 30*M, np.inf, limit=400)[0]
def closed(W, M, y=1.):
    """twice subtracted closed form for |W|<2M; exact"""
    x = W/2/M; r = math.sqrt(1/x/x-1); return y*y*W*W/4/PI**2*(1-r*math.asin(x))*1.
rows = [];
for W in (.2, .8, 1.4, 1.9): rows.append(dict(W=W, integral=dSig(W, 1.), closed=closed(W, 1.)))
out["real_part_below_threshold"] = rows
def cl(W, M):                                          # analytic continuation of the closed form to complex W
    import cmath; x = W/2/M; return W*W/4/PI**2*(1-cmath.sqrt(1/x/x-1)*cmath.asin(x))
W = 3+.1j; h = lambda k, f: f((lambda w: 4*w/(4*w*w-W*W)-1/w-W*W/4/w**3)(math.hypot(k, 1.)))*k*k/PI**2
num = complex(*[quad(h, 0, 5, args=(f,), points=[1.118], limit=800)[0]+quad(h, 5, np.inf, args=(f,), limit=400)[0] for f in (lambda z: z.real, lambda z: z.imag)])
out["complex_W_3+0.1i"] = dict(mode_sum=[num.real, num.imag], closed=[cl(W, 1.).real, cl(W, 1.).imag]); out["Im_closed_over_W2_beta_8pi_at_real_W=3"] = abs(cl(3+1e-12j, 1.).imag)/(9*beta(3, 1)/8/PI)
# --- sweep through the threshold: linear modes u,v of N, delta with frequency m(t)=m1-r t; loss of the number E/m against int Gamma dt
def sweep(r, y, m1=2.6, m2=1.7, kmax=6., Mn=1., DT=.05, base=None):
    if base is None: base = sweep(r, 0., m1, m2, kmax, Mn, DT, 0.)["loss_modes"] if y > 1e-2 else 0.      # adiabatic error of the measurement, run without N
    T = (m1-m2)/r; dk = .6*PI/(T+120); k = np.arange(dk/2, kmax, dk); w = np.hypot(k, Mn); c = 2*k*k*dk/2/PI**2; dt = DT; n = int(T/dt); t0 = 40.
    S5 = lambda z: 0. if z < 0 else 1. if z > 1 else z**3*(10-15*z+6*z*z); on = lambda t: S5(t/t0)*(1-S5((t-T-t0-20)/t0)); mass = lambda t: m1 if t < t0 else max(m1-r*(t-t0), m2)
    u = 0*k; v = 0*k; d, p = 1., 0.; cs, sn = np.cos(2*w*dt), np.sin(2*w*dt); A0 = y*(c/w).sum(); t = 0.; N = int((T+2*t0+50)/dt); tr = []; loc = 0.
    for i in range(N):
        m = mass(t+dt/2); g_ = on(t+dt/2); p -= dt/2*(m*m*d+g_*y*(c@u)+(g_*A0)*g_*y*0+g_*g_*A0*y*d); d += dt/2*p         # kick with the mass counterterm, half drift
        x = u+g_*y*d/w; u, v = x*cs-v*sn-g_*y*d/w, v*cs+x*sn; d += dt/2*p; p -= dt/2*(m*m*d+g_*y*(c@u)+g_*g_*A0*y*d); t += dt
        G = y*y*m*beta(m, Mn)/8/PI*g_*g_; loc += G*dt
        if i % 10 == 0: tr.append((t, m, (p*p+m*m*d*d)/2/m, loc))
    tr = np.array(tr); q = lambda a, b: tr[(tr[:, 0] > a) & (tr[:, 0] < b)]
    # logarithm of the number averaged over a few periods
    A = lambda a, b: np.log(q(a, b)[:, 2]).mean(); z = tr[-int(20/dt/10):]; full = math.log(m1/2)-np.log(z[:, 2]).mean()-base; cross = t0+(m1-2)/r; sr = math.sqrt(r); late = -(np.log(z[:, 2]).mean()-A(cross+3/sr-6, cross+3/sr+6)) if cross+3/sr+6 < t0+T else None
    return dict(r=r, y=y, loss_modes=full, loss_local=loc, relative=full/loc-1 if loc else None, measurement_offset_removed=base, leak_after_threshold_plus_3_over_sqrt_r=late, modes=len(k), steps=N)
out["sweep"] = []
for r in (.1, .03, .01, .003, .001):                 # y chosen so that the total loss is about 0.2
    y = math.sqrt(.2/sweep(r, 1e-3)["loss_local"])*1e-3; a, b = sweep(r, y), sweep(r, y/2); b["relative_y_to_0"] = (4*b["relative"]-a["relative"])/3; out["sweep"] += [a, b]; print(r, a["relative"], b["relative"], b["relative_y_to_0"], a["leak_after_threshold_plus_3_over_sqrt_r"], flush=True)
out["sweep_convergence"] = dict(half_step=sweep(.01, .2, DT=.025)["relative"], base=sweep(.01, .2)["relative"], larger_cutoff=sweep(.01, .2, kmax=12.)["relative"])
H0 = 2.13e-42*.68; mm = 2.; r = mm*H0
out["cosmology"] = dict(m_GeV=mm, dm_dt_GeV2=r, smearing_energy_sqrt_r_GeV=math.sqrt(r), relative_to_M_N_0p5GeV=math.sqrt(r)/.5, H0_over_M_N=H0/.5, Gamma_at_alpha_1e_20_GeV=2e-20)
save("d1_selfenergy.json", out); print({k: v for k, v in slim(out).items() if k not in ('widths', 'sweep')})
