"""Q3a. Direct test: homogeneous delta with explicit N modes and backreaction, no expansion. m=1. Channel P: B=(M, y delta, k); channel D: B=(M, 0, r k - deltadot/f).
Vacuum part of the force (one-loop potential) is removed: force y sum(s_y+y delta/w), energy sum(s.B+w). sum = 2 int d3k/(2pi)^3."""
from dlib import *
from scipy.special import jv
def runP(y, d0, M, T, k, w8, dt, every=20):
    """symplectic split; returns t, delta, p, E_delta, E_N, number of pairs"""
    c = w8*k*k/PI**2; s = np.zeros((3, len(k))); B = np.array([M+0*k, y*d0+0*k, k]); s = -B/np.sqrt((B*B).sum(0)); d, p = d0, 0.; o = []; n = int(T/dt)
    def kick(d): w = np.sqrt(k*k+M*M+y*y*d*d); return -d-y*(c@(s[1]+y*d/w))
    F = kick(d)
    for i in range(n+1):
        if i % every == 0: B[1] = y*d; w = np.sqrt((B*B).sum(0)); e = (s*B).sum(0)+w; o.append((i*dt, d, p, (p*p+d*d)/2, c@e, c@(e/2/w)))
        p += dt/2*F; d += dt/2*p; B[1] = y*d; s = bloch_step(s, B, dt); d += dt/2*p; F = kick(d); p += dt/2*F
    return np.array(o)
def rate(o, a, b):
    """slope of ln of the envelope energy: averages over full periods"""
    P = 2*PI; g = []; tt = np.arange(a, b, P)
    for x in tt: q = (o[:, 0] >= x) & (o[:, 0] < x+P); g.append(np.log(o[q, 3].mean()))
    return -np.polyfit(tt, g, 1)[0]
def grid(K, T, lo=0.): dk = .5*PI/T; k = np.arange(lo+dk/2, K, dk); return k, 0*k+dk
out = {}
def small():
    y = .5; G0 = y*y/8/PI; T = 70.; k, w = grid(3., T); r = []
    for M in (.02, .1, .25, .4, .45, .6):
        o = runP(y, 1e-3*G0/y, M, T, k, w, .05); e = o[:, 3]+o[:, 4]; g = rate(o, 6, T-8); b = beta(1, M); r.append(dict(M=M, rate=g, local=G0*b, ratio=g/(G0*b) if b else None, energy_error=float(np.max(abs(e/e[0]-1))))); print(r[-1], flush=True)
    # weaker coupling: relative correction to the width is of order y^2
    y2 = .25; k, w = grid(3., 200.); o = runP(y2, 1e-5, .25, 200., k, w, .05); r.append(dict(M=.25, y=y2, rate=rate(o, 6, 190), ratio=rate(o, 6, 190)/(y2*y2/8/PI*beta(1, .25))))
    # amplitude dependence without expansion: blocking when y delta > Gamma
    amp = []; k, w = grid(3., 100.)
    for a in (.01, .3, 1., 3., 10.):
        o = runP(y, a*G0/y, .25, 100., k, w, .05); amp.append(dict(y_delta_over_Gamma=a, energy_left_after_1p5_lifetimes=float(np.interp(1.5/(G0*beta(1, .25)), o[:, 0], np.convolve(o[:, 3], np.ones(6)/6, "same"))/o[0, 3]))); print(amp[-1], flush=True)
    return dict(small_amplitude=r, static_blocking=amp)
def large():
    r = []
    for Q in (10., 30., 100., 300.):
        for M in (.25,):
            y = 1e-2; K = 6*math.sqrt(Q); k = np.linspace(K/1200, K, 1200); w = 0*k+K/1200; dt = min(.004, .08/Q); o = runP(y, Q/y, M, 2*PI*1.05, k, w, dt, every=2); z = np.where(o[1:, 1]*o[:-1, 1] < 0)[0]
            # number between the crossings (delta at the turning point) and energy of N at the second crossing
            i1 = int(np.argmin(abs(o[:, 0]-PI))); n1 = 2*(Q)**1.5/8/PI**3*math.exp(-PI*M*M/Q); E2 = o[z[1], 4]; u = 1/PI**4*Q*Q*math.exp(-PI*M*M/Q)   # y delta0 m=Q
            r.append(dict(y_delta0_over_m=Q, M=M, pairs=o[i1, 5], pairs_formula=n1, ratio_pairs=o[i1, 5]/n1, E_N_at_delta_max=o[i1, 4], over_2nQ=o[i1, 4]/(2*Q*n1), E_N_at_second_crossing=E2, over_formula=E2/u, loss_over_perturbative_half_period=E2/(y*y/8/PI*beta(1, M)*(Q/y)**2/2*PI), energy_error=float(np.max(abs((o[:, 3]+o[:, 4])/(o[0, 3])-1))))); print(r[-1], flush=True)
    # strong backreaction for the energy test
    y = .7; Q = 30.; K = 6*math.sqrt(Q)*1.5; k = np.linspace(K/1500, K, 1500); o = runP(y, Q/y, .25, 40., k, 0*k+K/1500, .0025, every=20); e = o[:, 3]+o[:, 4]
    r.append(dict(strong_coupling_y=y, y_delta0_over_m=Q, energy_left=float(o[-125:, 3].mean()/o[0, 3]), energy_error=float(np.max(abs(e/e[0]-1))), perturbative_would_leave=math.exp(-y*y/8/PI*beta(1, .25)*40)))
    return r
def runD(th0, M, T, k, w8, dt, H=0., p=1.5, every=20):
    """prescribed theta=th0 cos t; both helicities; energy of N in units of m^4"""
    c = w8*k*k/PI**2/2; o = []; S = [-np.array([M+0*k, 0*k, r*k])/np.hypot(k, M) for r in (1, -1)]; n = int(T/dt)
    for i in range(n+1):
        t = i*dt
        if i % every == 0: w = np.hypot(k, M); o.append((t, sum(c@(M*s[0]+r*k*s[2]+w) for s, r in zip(S, (1, -1)))))
        thd = -th0*math.sin(t+dt/2)
        for j, r in enumerate((1, -1)): S[j] = bloch_step(S[j], np.array([M+0*k, 0*k, r*k-thd]), dt)
    return np.array(o), S
def gD(th): n = np.arange(1, int(2*th+20+6*th**.34)+1); return float((n**3*jv(n, 2*th)**2).sum()/th**2)           # loss/perturbative loss at first order in M^2
def dcheck():
    r = []; M = .004
    for th in (.1, .5, 1., 3., 10., 30.):
        T = 20*PI; K = 2*th+4; k = np.arange(.0025, K, .005 if th < 11 else .01); w = 0*k+k[1]-k[0]; o, S = runD(th, M, T, k, w, min(.05, .3/K)); i = [int(np.argmin(abs(o[:, 0]-j*PI))) for j in range(4, 20)]; sl = np.polyfit(o[i, 0], o[i, 1], 1)[0]
        pert = M*M*th*th/4/PI; r.append(dict(theta0=th, loss_over_perturbative=sl/pert, bessel_sum=gD(th), asymptotic_16_over_3pi_theta=16*th/3/PI)); print(r[-1], flush=True)
    return r
if __name__ == "__main__":
    out = dict(small=small(), large_P=large(), D=dcheck()); save("d3_modes.json", out)
