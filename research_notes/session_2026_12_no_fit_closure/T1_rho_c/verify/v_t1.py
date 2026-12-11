#!/usr/bin/env python3
"""Independent verifier for T1 (different route: Planck-mass natural units, analytic extremal
Kerr-Hayward condition, full scalar+vector+fluid stress for C5)."""
import json, math
from pathlib import Path
import mpmath as mp
import sympy as sp
mp.mp.dps = 30
HERE = Path(__file__).resolve().parent
W0, LAM = mp.mpf(859), mp.mpf('1.05')
MOM = mp.mpf('782.6'); QPHI = MOM / W0; GOM = mp.mpf('10.12')
HBARC = mp.mpf('197.3269804')          # MeV fm
HBAR_MEVS = mp.mpf('6.582119569e-22')
G, C, MSUN = mp.mpf('6.6743e-11'), mp.mpf(299792458), mp.mpf('1.98841e30')
MEVJ = mp.mpf('1.602176634e-13')
# Planck mass route: G = hbar c / M_pl^2  -> M_pl in MeV
hbar_SI = HBAR_MEVS * MEVJ
MPL = mp.sqrt(hbar_SI * C / G) * C**2 / MEVJ     # MeV
fm_per_MeVinv = HBARC                              # 1 MeV^-1 = 197.327 fm
def ell_km(rho):  # rho in MeV^4 ; H^2 = 8 pi rho /(3 Mpl^2) ; ell = 1/H in MeV^-1
    H = mp.sqrt(8 * mp.pi * rho / (3 * MPL**2))
    return (1 / H) * fm_per_MeVinv * mp.mpf('1e-18')
RG = G * MSUN / C**2 / 1000  # km
UW0 = LAM * W0**4 / 4
out = {"M_pl_MeV": float(MPL)}
def kerr_hayward_amax(mu):
    # extremal: Delta=0 and Delta'=0 with Delta = r^2 - 2 r m(r) + a^2, m = r^3/(r^3+2 mu^2), M=1
    # a^2 = max_r [2 r m - r^2]; dF/dr = 0 solved by findroot near r~1
    F = lambda r: 2 * r**4 / (r**3 + 2 * mu**2) - r**2
    dF = lambda r: mp.diff(F, r)
    rs = [mp.mpf(x) / 40 for x in range(1, 121)]
    best = max(rs, key=F)
    r = mp.findroot(dF, best)
    v = F(r)
    return float(mp.sqrt(v)) if v > 0 else 0.0
def cons(rho):
    l = ell_km(rho); lg = l / RG
    d = {"ell_km": float(l), "M_crit": float(3 * mp.sqrt(3) / 4 * lg), "M_baby": float(lg / 2),
         "Tmax_61.75": float((30 * rho / (mp.pi**2 * 61.75))**0.25),
         "Tmax_47.5": float((30 * rho / (mp.pi**2 * 47.5))**0.25),
         "rho_MeV_fm3": float(rho / HBARC**3)}
    d["a_max"] = {m: kerr_hayward_amax(lg / m) for m in (2.6, 3.0, 5.4, 8.0, 12.4, 21.2, 30.0, 62.0)}
    # check: Hayward M_crit via the extremal condition at a=0 (independent of the 3sqrt3/4 formula)
    mu_c = mp.findroot(lambda mu: kerr_hayward_amax(mu) - 1e-9 if False else
                       (lambda r: 2 * r**4 / (r**3 + 2 * mu**2) - r**2)(mp.mpf(4)/3 * 1) , 0.7)  # dummy
    return d
for lab, rho in [("UW0", UW0), ("W04", W0**4), ("UMS0", LAM * W0**4 / 8)]:
    out[lab] = cons(rho)
# independent check of Hayward static critical ratio: f=1-2Mr^2/(r^3+2M l^2); f=f'=0
r, M, l = sp.symbols('r M l', positive=True)
f = r**3 + 2*M*l**2 - 2*M*r**2   # numerator
sol = sp.solve([f, sp.diff(f, r)], [r, M], dict=True)
out["hayward_extremal"] = [str(s) for s in sol]
# spin bounds: ell_max such that a_max = a_obs
def mu_for(a):
    return mp.findroot(lambda mu: kerr_hayward_amax(mu) - a, (mp.mpf('0.01'), mp.mpf('0.76')), solver='anderson')
sb = {}
for name, m, a in [("CygX1", 21.2, 0.9985), ("GRS1915", 12.4, 0.98)]:
    mu = mu_for(a); lmax = mu * m * RG
    rho_min = 3 * MPL**2 / (8 * mp.pi) / (lmax / (fm_per_MeVinv * mp.mpf('1e-18')))**2
    sb[name] = {"ell_max_km": float(lmax), "rho_min_over_UW0": float(rho_min / UW0),
                "rho_min_over_W04": float(rho_min / W0**4),
                "M_min_UW0": float(ell_km(UW0) / RG / mu), "M_min_W04": float(ell_km(W0**4) / RG / mu)}
out["spin_bounds"] = sb
# C3
m_t = mp.sqrt(LAM) * W0
tau = HBAR_MEVS / m_t
t_dyn = ell_km(UW0) * 1000 / C
out["C3"] = {"m_tach": float(m_t), "tau_s": float(tau), "tdyn_s": float(t_dyn), "ratio": float(tau / t_dyn),
             "hbarH_MeV": float(HBAR_MEVS * C / (ell_km(UW0) * 1000))}
# C4 (contract generator): E_vec = g^2 n^2/(2 q^2 W^2)
n0 = mp.mpf('0.16') * HBARC**3
out["C4_y_eq"] = float(mp.sqrt(GOM**2 * n0**2 / (2 * QPHI**2 * UW0)) / W0)
out["C4_ratio_at_W0"] = float(GOM**2 * n0**2 / (2 * MOM**2) / UW0)
# C5: full static spherically-symmetric stress with W(r), A0(r), and an isotropic baryon fluid
# Flat-space local check suffices for the algebraic sign identities (metric factors positive).
Wp, E, A0, Wv, q, rhoB, pB, U = sp.symbols("Wp E A0 W q rho_B p_B U", real=True)
# T^t_t, T^r_r, T^th_th (mixed, signature +---): scalar: rho=Wp^2/2+U, p_r=Wp^2/2-U, p_t=-Wp^2/2-U
# Maxwell radial electric: rho=E^2/2, p_r=-E^2/2, p_t=+E^2/2
# Higgs-mass term m^2 A0^2/2 (m=qW) static A0: rho=+m^2A0^2/2, p_r=p_t=+m^2A0^2/2  (from L=+m^2 A.A/2)
mA2 = q**2 * Wv**2
rho = Wp**2/2 + U + E**2/2 + mA2*A0**2/2 + rhoB
pr = Wp**2/2 - U - E**2/2 + mA2*A0**2/2 + pB
pt = -Wp**2/2 - U + E**2/2 + mA2*A0**2/2 + pB
out["C5_full"] = {"rho+p_r": str(sp.expand(rho + pr)), "rho+p_t": str(sp.expand(rho + pt))}
# verify the Higgs-mass and Maxwell pieces by a genuine metric variation in sympy
gi = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"g{min(i,j)}{max(i,j)}"))
eta = sp.diag(1, -1, -1, -1)
Al = sp.Matrix([A0, 0, 0, 0])            # A_mu lower
Fl = sp.zeros(4, 4); Fl[1, 0] = E; Fl[0, 1] = -E  # F_{r t}=E (radial along x)
Fsq = sum(gi[a, b]*gi[c, d]*Fl[a, c]*Fl[b, d] for a in range(4) for b in range(4) for c in range(4) for d in range(4))
AA = sum(gi[a, b]*Al[a]*Al[b] for a in range(4) for b in range(4))
Lv = -Fsq/4 + mA2*AA/2
T = sp.zeros(4, 4)
for i in range(4):
    for j in range(4):
        dL = sp.diff(Lv, gi[i, j]) / (1 if i == j else 2)
        T[i, j] = 2*dL - eta[i, j]*Lv
T = T.subs({gi[i, j]: eta[i, j] for i in range(4) for j in range(4)})
Tmix = eta * T  # T^mu_nu = eta^{mu a} T_{a nu}
out["C5_vector_metric_variation"] = {"rho=T^t_t": str(sp.simplify(Tmix[0, 0])),
                                     "p_r=-T^x_x": str(sp.simplify(-Tmix[1, 1])),
                                     "p_t=-T^y_y": str(sp.simplify(-Tmix[2, 2]))}
(HERE / "v_t1_results.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
