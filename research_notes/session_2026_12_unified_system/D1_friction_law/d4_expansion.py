"""Q3b. N production by a prescribed oscillation in a matter era (backreaction is of order y^2 and drops out of the ratio). m=1.
(1) small amplitude: passage of a mode through k=beta m/2, occupation against 1-exp(-f0), f0=pi (y delta/m)^2 m/(2 H beta^2). (2) broad regime in P: work done on N per Hubble time in units y^2 rho_delta. (3) broad regime in D."""
from dlib import *
def run(Q, H, k, M=.25, T=None, dt=.05, D=False, work=False, w8=None):
    """Q=y delta0/m (P) or theta0=delta0/f (D) at t=0; phase starts at the maximum. returns s, a, theta-dot, accumulated work a^3"""
    s = np.zeros((3, len(k))); a = 1.; n = int(T/dt); th = lambda t: Q/(1+1.5*H*t)*math.cos(t); W = 0.; tr = []; hel = (1, -1) if D else (1,)
    S = []
    for r in hel:
        t = 0.; td = (th(1e-4)-th(-1e-4))/2e-4 if D else 0.; B = np.array([M+0*k, (0*k if D else th(0.)+0*k), r*k-(td if D else 0.)]); S.append(-B/np.sqrt((B*B).sum(0)))
    ext = lambda t: 1/math.sqrt(1)*1.
    for i in range(n):
        t = (i+.5)*dt; a = (1+1.5*H*t)**(2/3); kk = k/a; q0, q1 = th(i*dt), th((i+1)*dt); x = Q/(1+1.5*H*t)*(-math.sin(t)-1.5*H/(1+1.5*H*t)*math.cos(t))
        for j, r in enumerate(hel):
            B = np.array([M+0*k, 0*k if D else th(t)+0*k, r*kk-(x if D else 0.)]); s0 = S[j]; S[j] = bloch_step(s0, B, dt)
            if work:
                if D: W += a**3*float(w8@(r*kk*(S[j][2]-s0[2])+M*(S[j][0]-s0[0])))/2/a**3
                else: sm = (s0[1]+S[j][1])/2; W += a**3*(q1-q0)*float((w8/a**3)@(sm+th(t)/np.sqrt((B*B).sum(0))))
        if work and i % work == 0: tr.append((t, a, W, Q/(1+1.5*H*t)))
    return S, a, np.array(tr)
def occ(S, a, k, M): w = np.hypot(k/a, M); return (1+(S[0]*np.array([M+0*k, 0*k, k/a])).sum(0)/w)/2
def narrow():
    r = []
    for M, Q, H in ((.02, .02, 1e-3), (.02, .04, 1e-3), (.02, .08, 1e-3), (.25, .02, 1e-3), (.25, .04, 3e-3), (.4, .02, 1e-3), (.4, .02, 3e-3), (.45, .01, 1e-3)):
        b = beta(1, M); k = np.linspace(b/2*1.12, b/2*1.35, 61); T = ((1.6)**1.5-1)/1.5/H; S, a, _ = run(Q, H, k, M, T); n = occ(S, a, k, M); ac = k/(b/2); Qc = Q*ac**-1.5; Hc = H*ac**-1.5; f0 = PI*Qc**2/2/Hc/b**2
        r.append(dict(M=M, Q=Q, H=H, f0_mean=float(f0.mean()), occupation=float(n.mean()), formula=float((1-np.exp(-f0)).mean()), ratio=float(n.mean()/(1-np.exp(-f0)).mean()))); print(r[-1], flush=True)
    return r
def broad():
    r = []
    for Q, H in ((100., .1), (100., .03), (100., .01), (30., .03), (30., .01), (30., .003)):
        K = 9*math.sqrt(Q); k = (np.arange(500)+.5)*K/500; w8 = k*k/PI**2*K/500; Nf = 2.; T = min((math.exp(1.5*Nf)-1)/1.5/H, 600.); S, a, tr = run(Q, H, k, .25, T, dt=min(.01, .12/Q), work=20, w8=w8)
        # work in comoving energy; rho_delta a^3=Q^2/2 (units 1/y^2); average over the last half of the time in ln a
        la = np.log(tr[:, 1]); i = la > la[-1]*.3; sl = np.polyfit(la[i], tr[i, 2], 1)[0]/(Q*Q/2); r.append(dict(Q0=Q, H0=H, efolds=la[-1], Q_end=tr[-1, 3], work_total_over_y2_rho=tr[-1, 2]/(Q*Q/2), slope_per_efold_over_y2=sl, max_over_y2=float(np.max(tr[:, 2]))/(Q*Q/2), perturbative_same_time_over_y2=float(beta(1, .25)/8/PI*tr[-1, 0]))); print(r[-1], flush=True)
    return r
def broadD():
    r = []
    from d3_modes import gD
    for th, H, M in ((30., .03, .02), (10., .01, .02), (30., .03, .1), (30., .01, .1), (30., .01, .25), (10., .01, .1), (10., .003, .25)):
        K = 1.3*th+4; k = (np.arange(900)+.5)*K/900; w8 = 2*k*k/PI**2/2*K/900; T = min((math.exp(1.5)-1)/1.5/H, 400.); S = None
        # both helicities with weight 1/2 each of the pair density k^2dk/pi^2; energy at the end against first order sum
        SS, a, _ = run(th, H, k, M, T, dt=min(.02, .2/K), D=True); tt = np.linspace(0, T, 4001); at = (1+1.5*H*tt)**(2/3); thv = th*at**-1.5
        # occupation created at physical momentum p at time t is carried to k; energy at the end: redshifted; compare number of pairs instead of the energy
        x = th/(1+1.5*H*T)*(-math.sin(T)-1.5*H/(1+1.5*H*T)*math.cos(T)); n = 0.
        for j, q in enumerate((1, -1)): B = np.array([M+0*k, 0*k, q*k/a]); w = np.sqrt((B*B).sum(0)); n += (w8/2)@((1+(SS[j]*B).sum(0)/w)/2)
        from scipy.special import jv
        def rn(z): m_ = np.arange(1, int(2*z+20+6*z**.34)+1); return M*M/4/PI*float((m_**2*jv(m_, 2*z)**2).sum())        # pairs per time and volume, first order in M^2
        N1 = float(np.trapezoid([rn(z)*x_**3 for z, x_ in zip(thv[::40], at[::40])], tt[::40])); r.append(dict(theta0=th, H0=H, M=M, pairs=float(n), first_order=N1, ratio=float(n/N1), mean_occupation=float(n/(th**3/3/PI**2)))); print(r[-1], flush=True)
    return r
if __name__ == "__main__":
    o = {}
    import time
    if len(sys.argv) > 1: o = json.load(open(HERE+"/d4_expansion.json"))
    for f in ([broadD] if len(sys.argv) > 1 else (narrow, broad, broadD)): t0 = time.time(); o[f.__name__] = f(); print(f.__name__, time.time()-t0, flush=True); save("d4_expansion.json", o)
