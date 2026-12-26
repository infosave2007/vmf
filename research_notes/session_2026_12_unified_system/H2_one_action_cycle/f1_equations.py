#!/usr/bin/env python3
"""F1: equations of motion from the action by minisuperspace variation; energy exchange; cuscuton law."""
import json
from pathlib import Path

import sympy as sp

t = sp.symbols("t")
a, N, phi, chi, Psi = (sp.Function(n, positive=n in "aN")(t) for n in ("a", "N", "phi", "chi", "Psi"))
V, F, U = sp.Function("V"), sp.Function("F"), sp.Function("U")
W = sp.Function("W")
D = lambda f: sp.diff(f, t)  # noqa: E731

# sqrt(2X)=Psidot/N for the branch Psidot>0; mu^2 is absorbed into Psi. R/2 -> -3 a adot^2/N.
L = (-3 * a * D(a)**2 / N + a**3 * (D(phi)**2 / (2 * N) - N * V(phi) + F(phi) * D(chi)**2 / (2 * N) - N * W(phi, chi)
                                    - D(Psi) - N * U(Psi)))


def euler(q):
    return sp.simplify(sp.diff(L, q) - D(sp.diff(L, D(q))))


unit = lambda e: sp.simplify(e.subs(N, 1).doit())  # noqa: E731
H = D(a) / a
rho = D(phi)**2 / 2 + V(phi) + F(phi) * D(chi)**2 / 2 + W(phi, chi)
ent = D(phi)**2 + F(phi) * D(chi)**2
Fp = sp.diff(F(phi), phi)
Wp, Wc = sp.diff(W(phi, chi), phi), sp.diff(W(phi, chi), chi)
eq_phi = D(D(phi)) + 3 * H * D(phi) + sp.diff(V(phi), phi) + Wp - Fp * D(chi)**2 / 2
eq_chi = D(F(phi) * D(chi)) + 3 * H * F(phi) * D(chi) + Wc
res = {}
res["lapse: 3H^2=rho+U"] = sp.simplify(unit(sp.diff(L, N)) / a**3 - (3 * H**2 - rho - U(Psi)))
res["Psi: U_Psi=3H"] = sp.simplify(unit(euler(Psi)) / a**3 - (3 * H - sp.diff(U(Psi), Psi)))
res["phi: with F' chidot^2/2 and W_phi"] = sp.simplify(unit(euler(phi)) / a**3 + eq_phi)
res["chi"] = sp.simplify(unit(euler(chi)) / a**3 + eq_chi)
ray = unit(euler(a)) / (3 * a**2)  # 2 Hdot+3H^2+p_tot=0 with p_cusc=-Psidot-U
res["a: 2Hdot=-(rho+p)+Psidot"] = sp.simplify(ray - (2 * D(H) + 3 * H**2 + ent - rho - D(Psi) - U(Psi)))

# Energy exchange with ordinary friction F Gamma chidot, fluids with fractions 1-B and B.
v, w, Hs, Vp, Wps, Wcs, Fs, Fps, G, B, rr, rm = sp.symbols("v w H V_p W_p W_c F F_p Gamma B rho_r rho_m")
vd = -3 * Hs * v - Vp - Wps + Fps * w**2 / 2
wd = (-3 * Hs * Fs * w - Wcs - Fs * G * w - Fps * v * w) / Fs
rrd, rmd = -4 * Hs * rr + (1 - B) * Fs * G * w**2, -3 * Hs * rm + B * Fs * G * w**2
rhod = v * vd + Vp * v + Fps * v * w**2 / 2 + Fs * w * wd + Wps * v + Wcs * w + rrd + rmd
P = v**2 + Fs * w**2 + sp.Rational(4, 3) * rr + rm
res["energy: rhodot+3H(rho+p)=0 with decay"] = sp.simplify(rhod + 3 * Hs * P)

# The law rho=x+2 d x_s(1-exp(-x/x_s)), 3H^2=x(1-x) solves U_Psi=3H, and depends on matter only through rho.
q, d0, xs = sp.symbols("q delta0 x_s", positive=True)
x = sp.cos(q)**2
Us = -x**2 - 2 * d0 * xs * (1 - sp.exp(-x / xs))
dPsi = 4 / sp.sqrt(3) * (x + d0 * sp.exp(-x / xs))
Hq = sp.sin(q) * sp.cos(q) / sp.sqrt(3)
res["law: U_Psi=3H"] = sp.simplify(sp.diff(Us, q) - 3 * Hq * dPsi)
res["law: 3H^2=rho+U"] = sp.simplify(3 * Hq**2 - (x + 2 * d0 * xs * (1 - sp.exp(-x / xs)) + Us))
# Raychaudhuri: 2 dH/dq qdot = -P + dPsi qdot with energy conservation rho_q qdot=-3 H P.
rhoq = sp.diff(x + 2 * d0 * xs * (1 - sp.exp(-x / xs)), q)
PP = sp.symbols("P")
qd = -3 * Hq * PP / rhoq
res["law: Raychaudhuri for any enthalpy P"] = sp.simplify(2 * sp.diff(Hq, q) * qd + PP - dPsi * qd)
# Valley chi=A(phi): effective kinetic factor.
A = sp.Function("A")
Lv = a**3 * (D(phi)**2 / 2 * (1 + F(phi) * sp.Derivative(A(phi), phi)**2) - V(phi))
full = a**3 * (D(phi)**2 / 2 + F(phi) * D(A(phi))**2 / 2 - V(phi))
res["valley chi=A(phi): kinetic factor 1+F A'^2"] = sp.simplify((Lv - full).doit())
out = {k: str(e) for k, e in res.items()}
print(json.dumps(out, indent=1))
assert all(e == 0 for e in res.values())
Path(__file__).with_name("f1_equations.json").write_text(json.dumps({
    "residuals": out,
    "note": "Psi enters only through U(Psi) and Psidot; chi and W add to rho and to the enthalpy, the relation H(rho) is unchanged."},
    indent=1))
