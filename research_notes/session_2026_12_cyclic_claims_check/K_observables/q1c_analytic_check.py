#!/usr/bin/env python3
"""Q1 cross-check of the numerical Bogoliubov code (variant A) against an analytic long-wavelength result.
For kination contraction joined to kination expansion through a short bounce (a ~ |tau|^(1/2) on both sides), matching h and a^2 h'
across the bounce gives  beta = (2i/pi) L,  alpha = 1 + (2i/pi) L,  L = ln(k tau_b/2) + gamma_E,  so n_k = (4/pi^2) L^2  for k tau_b << 1,
with one constant tau_b of the order of the bounce duration.  Test: the tau_b extracted from the numerical n_k must be the same for all small k."""
import json, math
import q1_gw as q
out = []
for k in (0.003, 0.01, 0.03, 0.1):
    n = q.run_mode_A(k)
    L = -math.sqrt(n*math.pi**2/4)
    tau_b = 2*math.exp(L - 0.5772156649)/k
    out.append(dict(k=k, n_numeric=n, tau_b_extracted=tau_b))
    print(out[-1])
json.dump(out, open('q1c_analytic_check.json', 'w'), indent=1)
