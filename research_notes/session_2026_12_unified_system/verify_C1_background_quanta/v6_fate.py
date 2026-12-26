"""Share of chi quanta (own full spectrum, extended below the table) in the energy at decay: own quadrature in conformal/cosmic history made of kination, chi quanta and gravitons, and the chi condensate solved by vbg. Decay rate alpha m^2/E."""
from joint import *
J = json.load(open("v2_joint.json")); out = {}
for k in ("pd_dovekie_d1:1e-15:1e-20", "pd_dovekie_d1:1e-13:1e-20", "pd_dovekie_d1:4e-13:6e-23", "pd_dovekie_d1:1e-15:1e-06"):
    r = J[k]; P, U, I, _ = background(FITS["pd_dovekie_d1"], r["m"], r["alpha"], r["R0_over_hbar"]*HB, r["P"], C=r["C"]); o = U.cyc(I["phase"], .5, stopH=1e4*I["H0"], trace=True)
    T = Track(P, dmax=28.); ks = 10.**np.arange(-3, 1.2, .1); n = modes(T, T.lnF(C=r["C"], dl=r["delta"]), ks)
    g = o["fluid"]; f = o["field"]; Nd = float(np.interp(1., g.y[4], g.t)); m, al = U.m, U.al
    N = np.concatenate([np.linspace(f.t[0], f.t[-1], 4000)[:-1], np.linspace(g.t[0], min(Nd+3, g.t[-1]), 8000)]); hh = []
    for x in N:
        a3 = math.exp(3*x)
        if x < f.t[-1]: y = f.sol(x); F = 1.; mm = U.mass(y[0])[0]; w = y[3]/a3; hh.append((y[1]/a3)**2/2+w*w/2+mm*mm*U.u(y[2])[0]+y[4]/a3/math.exp(x)+y[5]/a3)
        else: y = g.sol(x); hh.append((y[1]/a3)**2/2+(o["X0"]*math.exp(-y[4])+y[3])/a3+y[2]/a3/math.exp(x))
    H = np.sqrt(np.array(hh)/3); ma = np.where(N < f.t[-1], [U.mass(f.sol(min(x, f.t[-1]))[0])[0] if x < f.t[-1] else m for x in N], m)
    # low k: k^3 n const above k_osc=a H where H=m (frozen spectrum entering in kination)
    j = int(np.argmax(ma > H)); kosc = math.exp(N[j])*H[j]; kl = np.exp(np.linspace(math.log(kosc), math.log(ks[0]), 60)); kk = np.r_[kl, ks[1:]]; nk = np.r_[n[0]*(ks[0]/kl)**3, n[1:]]
    E = np.sqrt(ma[:, None]**2+(kk*np.exp(-N)[:, None])**2); tau = np.concatenate([np.zeros((1, len(kk))), np.cumsum((al*ma[:, None]**2/E/H[:, None])[1:]*np.diff(N)[:, None], axis=0)])
    rq = HB*np.exp(-3*N)*np.trapezoid(kk**3*nk*E*np.exp(-tau)/2/math.pi**2, np.log(kk), axis=1); s = rq/np.array(hh); i = int(np.argmin(abs(N-Nd)))
    c = np.exp(-g.y[4]); dom = [float(x) for x in N if x > f.t[-1]]
    out[k] = q = dict(share_at_decay=float(s[i]), max_share_after_decay=float(s[i:].max()), S_bound_3x=float(3*s[i:].max()), N_decay=Nd, quanta_left_3_efolds_after=float(np.exp(-tau[-1]).max()), k_osc=kosc); print(k, q, flush=True); json.dump(out, open("v6_fate.json", "w"), indent=1)
