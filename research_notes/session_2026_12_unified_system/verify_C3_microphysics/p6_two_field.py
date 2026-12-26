"""Own integrator, chi resolved to the decay: W=F m^2 (chi-eps phi)^2/2 (variant M2) against W=F m^2 chi^2/2 (variant C), alpha large so that no averaging is used.
Conformal-free form: variables phi, v, y=chi-eps phi, w=chi. in e-folds. Compared: freeze point and N1 at radiation. Released chi: drift integral with pi=a^3 F chi. conserved is the builder's; here only the map of the first half of the cycle is tested."""
from p0 import *
sys.path.insert(0, os.path.join(ROOT, "verify_H2_one_action_cycle"))
from vmod import tune, fits, Uni
from scipy.integrate import solve_ivp
def run(U, H0, eps, disp, al, m, Hstop=1e8):
    """disp = chi-eps phi_eff at the start of the cycle measured from eps*phi with phi the bounce value"""
    ph = 1.309018009; chi = disp+eps*ph; F, lp = math.exp(U.lnF(ph)[0]), U.lnF(ph)[1]; v = math.sqrt(2*(1-U.V(ph)[0]-U.R0))
    def der(H, p, v, c, w):
        V, Vp = U.V(p); l, lp = U.lnF(p); F = math.exp(l); mm, mp = U.mass(p); mm *= m/U.m; mp *= m/U.m; y = c-eps*p; yd = w-eps*v; g = al*mm
        # friction force on y: -F g yd in chi equation and +eps F g yd in phi equation, heat F g yd^2
        return V+F*mm*mm*y*y/2, F, F*g*yd*yd, -3*H*v-Vp-F*(lp*mm*mm+2*mm*mp)*y*y/2+eps*F*mm*mm*y+eps*F*g*yd+lp*F*w*w/2, -(3*H+lp*v)*w-g*yd-mm*mm*y
    # bounce: angle q, x=cos^2 q, H=sin q cos q/sqrt3, dq/dt=sqrt3/2 (rho+p)
    def fb(t, z):
        p, v, c, w, q, n, R = z; H = math.sin(q)*math.cos(q)/math.sqrt(3); _, F, h, dv, dw = der(H, p, v, c, w); return [v, dv, w, dw, math.sqrt(3)/2*(v*v+F*w*w+4/3*R*math.exp(-4*n)), H, h*math.exp(4*n)]
    e = lambda t, z: z[4]-1.25
    e.terminal = True
    s = solve_ivp(fb, (0, 50), [ph, v, chi, 0., 0., 0., U.R0], method="DOP853", rtol=1e-11, atol=[1e-13]*6+[1e-32], events=e); p, v, c, w, q, n, R = s.y[:, -1]
    def H_(n, z): W, F, *_ = der(0., *z[:4]); r = z[1]**2/2+F*z[3]**2/2+W+z[4]*math.exp(-4*n); return math.sqrt(r*max(1-r, 1e-9)/3)
    def f(n, z):
        H = H_(n, z); _, F, h, dv, dw = der(H, *z[:4]); return [z[1]/H, dv/H, z[3]/H, dw/H, h*math.exp(4*n)/H]
    e2 = lambda n, z: math.log(H_(n, z)/(Hstop))
    e2.terminal = True
    # v and w fall by many decades: rescale time variables through relative tolerance only
    s = solve_ivp(f, (n, 80), [p, v, c, w, R], method="DOP853", rtol=1e-10, atol=[1e-12, 1e-60, 1e-60, 1e-60, 1e-60], events=e2); return s.t[-1], s.y[0, -1], s.status
if __name__ == "__main__":
    o = {"note": "displacement at the freeze point set to -0.5 in both variants, P=41.7 not refitted"}
    for mG, al in ((2e3, .1), (2e3, .04)):
        m = mG/UNIT; HS1 = 3e-3*al*m; U, I = tune(fits()["pd_dovekie_d1"], chi0=.5, m=m, al=al, R0=R0C, P=41.7, C=249., fitm=False); H0 = I["H0"]; r = {}
        ref = U.cyc(I["phase"], .5, stopH=HS1); r["check_against_vbg_C"] = dict(N_vbg=ref["N"], N_own=run(U, H0, 0., .5, al, m, HS1)[0])
        for lab, eps in (("C", 0.), ("M2", .01574)):
            sh = 0.
            for _ in range(4 if eps else 0): sh = eps*(run(U, H0, eps, -.5+sh, al, m, HS1)[1]-1.309018009)
            q = np.array([run(U, H0, eps, d+sh, al, m, HS1)[:2] for d in (-.53, -.515, -.5, -.485, -.47)]); D = lambda x: (x[0]-8*x[1]+8*x[3]-x[4])/12/.015; D2 = lambda x: (-x[0]+16*x[1]-30*x[2]+16*x[3]-x[4])/12/.015**2; N1 = D(q[:, 0]); r[lab] = dict(eps=eps, N1=N1, fNL=5/6*D2(q[:, 0])/N1**2, r_shift=-D(q[:, 1])/N1/2/math.sqrt(6), phi_stop=q[2, 1])
        o[f"m={mG:g} GeV, alpha={al}"] = r; print(mG, al, r, flush=True); save("p6_two_field.json", o)
