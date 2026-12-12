# Own relativistic Cowling l=2 f-mode for a barotropic star (equilibrium sound speed), 1.4 Msun NVG winner.
# Equations: W' = (de/dP)[w^2 r^2 e^{L-2Phi} V + Phi' W] - l(l+1) e^{L} V ;  V' = 2 Phi' V - e^{L} W / r^2
# surface: w^2 r^2 e^{L-2Phi} V + Phi' W = 0.  (standard barotropic Cowling system)
import math, json, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from v_rmf import Model
from v_tov import KAPPA, MSUN_KM
from v5_ns import FP, full_eos
nvg = Model.nvg(FP)
eos, _ = full_eos(nvg)
def background(pc, pstop=1e-9):
    def rhs(r, s):
        P, m, nu = s
        e = eos.eps(max(P, 1e-300)); fac = (m + 4*math.pi*r**3*P*KAPPA)/(r*(r-2*m))
        return [-(e+P)*fac, 4*math.pi*r*r*e*KAPPA, 2*fac]
    ev = lambda r, s: s[0]-pstop
    ev.terminal = True
    r0 = 1e-4
    sol = solve_ivp(rhs, (r0, 40), [pc, 4*math.pi/3*eos.eps(pc)*KAPPA*r0**3, 0.0], method="DOP853", rtol=1e-11, atol=1e-16, events=ev, dense_output=True, max_step=0.05)
    R = sol.t[-1]; M = sol.y[1, -1]
    shift = math.log(1-2*M/R) - sol.y[2, -1]
    return sol.sol, R, M, shift
def fmode(pc, l=2):
    bg, R, M, shift = background(pc)
    def surf(w):
        def rhs(r, y):
            W, V = y
            P, m, nu = bg(r); nu += shift
            e = eos.eps(P); dedp = eos.dedp(P)
            eL = 1/math.sqrt(1-2*m/r); dPhi = (m + 4*math.pi*r**3*P*KAPPA)/(r*(r-2*m))
            A = w*w*r*r*eL*math.exp(-nu)*V + dPhi*W
            return [dedp*A - l*(l+1)*eL*V, 2*dPhi*V - eL*W/(r*r)]
        r0 = 1e-3
        sol = solve_ivp(rhs, (r0, R), [r0**(l+1), -r0**l/l], method="DOP853", rtol=1e-10, atol=1e-30)
        W, V = sol.y[:, -1]
        P, m, nu = bg(R); nu += shift
        eL = 1/math.sqrt(1-2*m/R); dPhi = (m + 4*math.pi*R**3*P*KAPPA)/(R*(R-2*m))
        return (w*w*R*R*eL*math.exp(-nu)*V + dPhi*W)/abs(W)
    c = 299792.458
    fs = np.linspace(1500, 2800, 27); vals = [surf(2*math.pi*f/c) for f in fs]
    roots = [brentq(lambda f: surf(2*math.pi*f/c), fs[i], fs[i+1], xtol=1e-4) for i in range(len(fs)-1) if vals[i]*vals[i+1] < 0]
    return dict(M=M/MSUN_KM, R=R, f_Hz_roots=roots)
pc = brentq(lambda lp: background(math.exp(lp))[2]/MSUN_KM - 1.4, math.log(30), math.log(200), xtol=1e-9)
out = fmode(math.exp(pc)); print(out)
json.dump(out, open("v10_fmode.json", "w"), indent=1)
