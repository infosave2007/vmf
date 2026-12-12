#!/usr/bin/env python3
"""D3c: cross-check of the quoted bounce numbers with the parameters inferred from them (mu = 0.5, U''(0) = 0.05).
Not a reproduction: it assumes chi0 = 1, U0 = 0.05 and V = 0 near the bounce (these are guesses and are labelled as such)."""
import json
import numpy as np
from scipy.integrate import quad

mu, chi0, U0 = 0.5, 1.0, 0.05
U = lambda x: -U0*np.exp(-x*x/(2*chi0**2))
Up = lambda x: U0*x/chi0**2*np.exp(-x*x/(2*chi0**2))
Upp = lambda x: U0/chi0**2*(1 - x*x/chi0**2)*np.exp(-x*x/(2*chi0**2))
H = lambda x: Up(x)/(3*mu**2)
rho = lambda x: 3*H(x)**2 - U(x)
chidot = lambda x: 3*mu**2*2*rho(x)/(3*mu**4 - 2*Upp(x))          # free scalar: phidot^2 = 2 rho
out = {'assumed': dict(mu=mu, chi0=chi0, U0=U0, V_near_bounce=0.0),
       'r': 2*U0/(3*mu**4*chi0**2), 'min_denominator': 3*mu**4 - 2*Upp(0.0), 'quoted_min_denominator': 0.0875,
       'max 3H^2/|U|': max(3*H(x)**2/abs(U(x)) for x in np.linspace(0, 5, 50001)), 'quoted': 0.1962,
       'Hdot_b': Upp(0)*2*rho(0)/(3*mu**4 - 2*Upp(0)), 'quoted_Hdot_b': 0.05714,
       'NEC window duration int_{-chi0}^{chi0} dchi/chidot': quad(lambda x: 1/chidot(x), -chi0, chi0)[0], 'quoted_bounce_duration': 3.800,
       '1/sqrt(Hdot_b)': 1/np.sqrt(Upp(0)*2*rho(0)/(3*mu**4 - 2*Upp(0))),
       'H_max': H(chi0), 'time from chi=-3.5 to 3.5': quad(lambda x: 1/chidot(x), -3.5, 3.5)[0],
       'chidot at chi=3, 3.5, 4 (compare quoted min chidot 3.962e-3)': [chidot(3.0), chidot(3.5), chidot(4.0)]}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
