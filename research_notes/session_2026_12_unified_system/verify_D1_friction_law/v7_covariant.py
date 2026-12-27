"""V8, V9. Full numerical integration of phi, chi, N-fluid with varying F, A, m. Friction from the action against the code form F Gamma chidot^2. Check: Friedmann constraint carried by Hdot."""
import os, json, math
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.integrate import solve_ivp
HERE = os.path.dirname(os.path.abspath(__file__)); pi = math.pi
F = lambda p: math.exp(-1.5*math.tanh(p-1)); Fp = lambda p: -1.5/math.cosh(p-1)**2*F(p); A = lambda p: .4*math.sin(p); Ap = lambda p: .4*math.cos(p); m = lambda p: 3+math.tanh(p-2); mp_ = lambda p: 1/math.cosh(p-2)**2; V = lambda p: .3*math.exp(-p); Vp = lambda p: -V(p); G0 = .4
def run(kind):
    """kind: 'action' (both forces), 'no_phi' (force on phi left out), 'code' (F Gamma chidot on chi, energy F Gamma chidot^2, nothing on phi)"""
    def f(t, y):
        p, v, c, w, r, H, a = y; f_, fp, a_, ap, M, mp = F(p), Fp(p), A(p), Ap(p), m(p), mp_(p); s = math.sqrt(f_); d = s*(c-a_); dd = s*(w-ap*v)+fp/2/f_*d*v; G = G0*M; Wc = f_*M*M*(c-a_); Wp = fp*M*M*(c-a_)**2/2+f_*M*mp*(c-a_)**2-f_*M*M*(c-a_)*ap
        jc = s*G*dd if kind != "code" else f_*G*w; jp = (fp/2/f_*d-s*ap)*G*dd if kind == "action" else 0.; Q = G*dd*dd if kind != "code" else f_*G*w*w
        return [v, -3*H*v-Vp(p)+fp*w*w/2-Wp-jp, w, -(3*H+fp/f_*v)*w-Wc/f_-jc/f_, -4*H*r+Q, -(v*v+f_*w*w+4/3*r)/2, H]
    p, v, c, w, r = 0., .8, .9, .2, .05; rho = lambda y: y[1]**2/2+V(y[0])+F(y[0])*y[3]**2/2+F(y[0])*m(y[0])**2*(y[2]-A(y[0]))**2/2+y[4]
    y0 = [p, v, c, w, r, 0, 0]; y0[5] = math.sqrt(rho(y0)/3); s = solve_ivp(f, (0, 12), y0, method="DOP853", rtol=1e-12, atol=1e-14); return max(abs(3*y[5]**2/rho(y)-1) for y in s.y.T), s.y[:, -1].tolist()
out = {k: dict(zip(("constraint_drift", "end"), run(k))) for k in ("action", "no_phi", "code")}; print(out)
# D: strength of the derivative coupling: deltadot/f^2 against the unitarity scale of delta delta -> N N, amplitude ~ M E/f^2
D = []
for mm, al in ((1.988, 2.4e-23), (1.988, 2e-20), (25.84, 1.85e-21)):
    M = mm/4; f = 2*M/math.sqrt(8*pi*al); th = 6.8*math.sqrt(2)*1.988e14*2.435e18; D.append(dict(m=mm, alpha=al, f_GeV=f, deltadot_over_f2=th/f**2, theta_dot_over_4pif=th/f/(4*pi*f), first_oscillation=mm*.5*2.435e18/f**2, unitarity_energy_GeV=4*pi*f*f/M, thetadot_GeV=th/f, thetadot_over_unitarity=th/f/(4*pi*f*f/M)))
out["D"] = D; print(D); json.dump(out, open(os.path.join(HERE, "v7_covariant.json"), "w"), indent=0, default=float)
