"""Upper estimate of the kick given to chi by the decay bath before chi oscillates. chi of variant C is light while H>m; Langevin with noise 2 Gamma T hbar/(F a^3) per comoving k^3.
Bound: T replaced by its maximum over the whole cycle, response chi-dot/(3H) replaced by 1/H."""
from vn import *
out = []
for m, al in ((1e-17, 1e-6), (1e-14, 1e-20), (1e-11, 1e-6)):
    U, I = solve_C(m, al); o = U.cyc(I["phase"], .5, trace=True); hb = (E0/MPL)**4; rel = release(U, I); k = After(U, I, rel, .0096).k2()*math.exp(rel["n"]-o["n_end"]); fl, fd = o["fluid"], o["field"]
    rb = lambda n, R: (30*max(R-U.R0, 0)*math.exp(-4*n)/math.pi**2/106.75/hb)**.25; Tm = max(rb(n, fl.sol(n)[2]) for n in np.linspace(fl.t[0], fl.t[-1], 3000)); q = 0.; ns = np.linspace(fd.t[0], fd.t[-1], 3000)
    for n in ns:
        y = fd.sol(n); a3 = math.exp(3*n); F = math.exp(U.lnF(y[0])[0]); mm = U.mass(y[0])[0]; w = y[3]/a3/F; H = U.H((y[1]/a3)**2/2+F*w*w/2+U.V(y[0])[0]+F*mm*mm*y[2]**2/2+y[4]*math.exp(-4*n)+y[5]/a3)
        q += 2*al*mm*max(Tm, H)/F/a3/H**3*(ns[1]-ns[0])
    out.append(dict(m=m, alpha=al, T_max_over_m=Tm/m, k_l2_comoving=k, kick_rms_over_chi0_upper=math.sqrt(hb*k**3/2/math.pi**2*q)/.5)); print(out[-1])
json.dump(out, open("w8_hot.json", "w"), indent=1, default=float)
