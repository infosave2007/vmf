#!/usr/bin/env python3
"""B6 6.1: own sympy check of the only formal Theorem in Paper38 (tex:57-64): Hayward core invariants.
For ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2:  K = f''^2 + 4 f'^2/r^2 + 4 (1-f)^2/r^4,
R = -f'' - 4 f'/r + 2 (1-f)/r^2,  C^2 = (1/3) (f'' - 2 f'/r - 2 (1-f)/r^2)^2."""
import json
from pathlib import Path
import sympy as sp
r, M, l = sp.symbols("r M l", positive=True)
f = 1 - 2 * M * r**2 / (r**3 + 2 * M * l**2)
f1, f2 = sp.diff(f, r), sp.diff(f, r, 2)
K = f2**2 + 4 * f1**2 / r**2 + 4 * (1 - f) ** 2 / r**4
R = -f2 - 4 * f1 / r + 2 * (1 - f) / r**2
C2 = sp.Rational(1, 3) * (f2 - 2 * f1 / r - 2 * (1 - f) / r**2) ** 2
m = M * r**3 / (r**3 + 2 * M * l**2)
rho8pi = 2 * sp.diff(m, r) / r**2                    # 8 pi rho
sec = sp.simplify(-2 * rho8pi - r * sp.diff(rho8pi, r))  # 8 pi (rho + p_r + 2 p_t), p_r = -rho, p_t = -rho - r rho'/2
out = {"K(0)": str(sp.limit(K, r, 0)), "C2(0)": str(sp.limit(C2, r, 0)), "R(0)": str(sp.limit(R, r, 0)),
       "K_schwarzschild": str(sp.simplify(K.subs(l, 0))),
       "8pi_rho": str(sp.factor(sp.simplify(rho8pi))), "SEC_combination": str(sp.factor(sec)),
       "SEC_minus_paper_formula": str(sp.simplify(sec - 48 * M**2 * l**2 * (r**3 - M * l**2) / (r**3 + 2 * M * l**2) ** 3))}
Path(__file__).with_name("m4_paper38_theorem1.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
