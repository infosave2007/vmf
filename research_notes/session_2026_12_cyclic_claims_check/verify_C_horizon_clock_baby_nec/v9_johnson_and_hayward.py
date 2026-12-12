"""Two small independent derivations used in the recheck of C9 and C8.

(1) Johnson (thermal current) magnetic gradient noise above a conducting half-space, quasi-static limit.
    Thermal current density: two-sided PSD  S_J = 2 k_B T sigma  per component, delta-correlated in space.
    Biot-Savart: B_z(r0) = mu0/(4 pi) Int [J_x K_x + J_y K_y] d^3r, K_x = -R_y/R^3, K_y = R_x/R^3, R = r0 - r.
    PSD of a linear functional = S_J * Int (kernel^2) d^3r.  Result is written as coeff * mu0^2 k_B T sigma / d^n.
(2) Hayward metric as an effective GR source: rho, p_r, p_t; check NEC/WEC and SEC signs.
(3) demagnetising factor of a sphere: chi_eff = chi/(1 + chi/3).
Nothing from the downloaded package is imported or executed.
"""
import json
from pathlib import Path
import sympy as sp

rho, z, phi, d = sp.symbols("rho z phi d", positive=True)
Rx, Ry, Rz = rho * sp.cos(phi), rho * sp.sin(phi), z
X, Y, Z = sp.symbols("X Y Z", real=True)
R = sp.sqrt(X**2 + Y**2 + Z**2)
Kx, Ky = -Y / R**3, X / R**3

def coeff(kern_sq, power):
    e = kern_sq.subs({X: Rx, Y: Ry, Z: Rz})
    e = sp.simplify(e)
    I = sp.integrate(sp.integrate(sp.integrate(e * rho, (phi, 0, 2 * sp.pi)), (rho, 0, sp.oo)), (z, d, sp.oo))
    I = sp.simplify(I)
    # two-sided PSD = (mu0/4pi)^2 * 2 kT sigma * I  ->  coefficient of mu0^2 kT sigma / d^power
    return sp.nsimplify(sp.simplify(2 * I / (16 * sp.pi**2) * d**power))

c_Bz = coeff(Kx**2 + Ky**2, 1)
c_dxBz = coeff(sp.diff(Kx, X)**2 + sp.diff(Ky, X)**2, 3)
c_dzBz = coeff(sp.diff(Kx, Z)**2 + sp.diff(Ky, Z)**2, 3)

# Hayward: f = 1 - 2 m(r)/r, m = M r^3/(r^3 + 2 M l^2)
r, M, l = sp.symbols("r M l", positive=True)
m = M * r**3 / (r**3 + 2 * M * l**2)
rho_h = sp.simplify(sp.diff(m, r) / (4 * sp.pi * r**2))
p_r = -rho_h
p_t = sp.simplify(-rho_h - r * sp.diff(rho_h, r) / 2)
nec_t = sp.factor(sp.simplify(rho_h + p_t))
sec = sp.factor(sp.simplify(rho_h + p_r + 2 * p_t))

chi = sp.symbols("chi")
chi_eff = sp.simplify(sp.solve(sp.Eq(sp.Symbol("Mz"), chi * (1 - sp.Symbol("Mz") / 3)), sp.Symbol("Mz"))[0])  # H0 = 1

out = {
    "johnson_two_sided_coefficients": {
        "S_Bz * d / (mu0^2 kT sigma)": str(c_Bz),
        "S_dxBz * d^3 / (mu0^2 kT sigma)": str(c_dxBz),
        "S_dzBz * d^3 / (mu0^2 kT sigma)": str(c_dzBz),
        "old_package_value_3/(16 pi)_over_mine_parallel": str(sp.nsimplify(sp.Rational(3, 16) / sp.pi / c_dxBz)),
    },
    "hayward_effective_source": {
        "rho": str(sp.factor(rho_h)), "rho_plus_p_r": "0", "rho_plus_p_t": str(nec_t),
        "rho_plus_p_t_nonnegative": "numerator 18 M^2 l^2 r^3 /(4 pi (...)^3) is >= 0 for all r",
        "rho_plus_p_r_plus_2p_t (SEC)": str(sec), "SEC_sign_changes_at_r^3": str(sp.solve(sp.numer(sp.together(sec)), r)),
    },
    "demagnetisation": {"chi_eff": str(chi_eff), "chi_eff(-1)": str(chi_eff.subs(chi, -1)), "rate_factor": str(chi_eff.subs(chi, -1)**2)},
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
