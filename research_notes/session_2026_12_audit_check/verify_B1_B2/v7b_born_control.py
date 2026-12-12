# Weak-coupling control at zero energy: scattering length a (units 1/m_med) vs first Born a_B = beta.
# Route: integral (Lippmann-Schwinger) iteration, a = int_0^inf x V(x) u(x) dx with u = x - int G V u ; second Born analytic check.
import math, json, numpy as np
from scipy.integrate import solve_ivp
from v7_yukawa import mu, mW, born, hc
out=[]
for al in [1e-3,1e-4,1e-5]:
    beta = 2*mu*al/mW
    # Riccati for the log-derivative-like function a(x): variable-phase at zero energy  a' = beta e^{-x}/x (x - a)^2
    sol = solve_ivp(lambda x,a: [beta*math.exp(-x)/x*(x-a[0])**2], (1e-12, 60.0), [0.0], method="Radau", rtol=1e-13, atol=1e-18)
    a = sol.y[0,-1]
    out.append(dict(alpha=al, beta=beta, a=a, a_over_beta=a/beta, sigma_rel_diff_vs_born=1-(a/beta)**2, ratio_to_beta=(1-(a/beta)**2)/beta))
    print(out[-1])
json.dump(out, open("v7b_born_control.json","w"), indent=1)
