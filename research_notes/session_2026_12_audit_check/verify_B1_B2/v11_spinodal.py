# Own core-crust transition: thermodynamic and dynamical (finite-k) spinodal of beta-equilibrated npe(mu) matter.
# Route: full 6x6 Hessian of the energy functional e(W,Phi,V,b; n_p,n_n) by differentiating the complex-step gradient,
# field fluctuations eliminated with gradient terms k^2 Z (Z=+1 for W, +1/g_s^2 for Phi, -1 for V and b), Coulomb 4 pi alpha/(k^2+k_TF^2) on protons.
import math, json, numpy as np
from scipy.optimize import brentq, minimize_scalar
from v_rmf import Model, HC, PI2
from v5_ns import FP
m = Model.nvg(FP); gs = FP["g_s_ch"]; ALPHA = 1/137.035999
def full_grad(x):
    g = []
    for i in range(6):
        xc = [complex(v) for v in x]; xc[i] += 1e-30j
        g.append(m.energy(*xc).imag/1e-30)
    return np.array(g)
def hessian(x):
    H = np.zeros((6, 6)); sc = np.array([1.0, 1.0, 1.0, 1.0, x[4], x[5]])
    for j in range(6):
        h = 1e-5*max(abs(x[j]), 1.0) if j < 4 else 1e-5*x[j]
        xp = list(x); xm = list(x); xp[j] += h; xm[j] -= h
        H[:, j] = (full_grad(xp) - full_grad(xm))/(2*h)
    return 0.5*(H + H.T)
def analyse(n_fm3, ks=None):
    b = m.beta(n_fm3); n = n_fm3*HC**3; xp = b["xp"]
    s = m.solve(xp*n, (1-xp)*n)
    H = hessian(list(s["x"]) + [xp*n, (1-xp)*n])
    Hff, Hfn, Hnn = H[:4, :4], H[:4, 4:], H[4:, 4:]
    Z = np.diag([1.0, 1.0/gs**2, -1.0, -1.0])
    mue = b["mue"]; ke = math.sqrt(mue**2 - 0.511**2)
    dn_dmu = ke*mue/PI2
    if mue > 105.658: dn_dmu += math.sqrt(mue**2 - 105.658**2)*mue/PI2
    kTF2 = 4*math.pi*ALPHA*dn_dmu
    def lam(k, coulomb=True):
        C = Hnn - Hfn.T @ np.linalg.solve(Hff + k*k*Z, Hfn)
        if coulomb: C = C + np.array([[4*math.pi*ALPHA/(k*k + kTF2), 0], [0, 0]])
        return float(np.linalg.eigvalsh(C)[0])
    thermo = lam(0.0, coulomb=False)
    r = minimize_scalar(lambda k: lam(k), bounds=(5.0, 300.0), method="bounded", options={"xatol": 1e-3})
    return dict(n=n_fm3, thermo_min_eig=thermo, dyn_min_eig=r.fun, k_opt=r.x, P=b["prs"], xp=xp, mue=mue)
out = {}
for n in (0.06, 0.07, 0.08, 0.09, 0.10):
    a = analyse(n); print(a, flush=True)
nt_th = brentq(lambda n: analyse(n)["thermo_min_eig"], 0.07, 0.11, xtol=1e-7)
nt_dy = brentq(lambda n: analyse(n)["dyn_min_eig"], 0.06, 0.10, xtol=1e-7)
out["thermodynamic"] = analyse(nt_th); out["dynamical"] = analyse(nt_dy)
print(out)
json.dump(out, open("v11_spinodal.json", "w"), indent=1)
