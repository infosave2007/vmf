"""What happens in the runs of v4 that end with a numerical error: phi followed from the freeze point in expansion with radiation and matter; reversal of phidot means a trapped field."""
from joint import *
from scipy.integrate import solve_ivp
out = {}
for f, x in (("pd_dovekie_d1", .028), ("pd_dovekie_d1", .0309), ("pd_dovekie_d1", .034), ("pd_pantheonplus_d03", .05), ("pd_pantheonplus_d03", .054), ("pd_pantheonplus_d03", .0565), ("pd_dovekie_d03", .05)):
    P, U, I, _ = background(FITS[f], 1e-15, 1e-20, x*HB, 51., tol=1e-6); R, M = I["orr"]*I["x0"], I["om"]*I["x0"]; V = U.V
    h = lambda n, y: max(U.H((y[1]*math.exp(-3*n))**2/2+V(y[0])[0]+R*math.exp(-4*n)+M*math.exp(-3*n)), 1e-5*I["H0"])
    rev = lambda n, y: y[1]
    neg = lambda n, y: V(y[0])[0]
    rev.terminal = neg.terminal = True; rev.direction = neg.direction = -1
    s = solve_ivp(lambda n, y: [y[1]*math.exp(-3*n)/h(n, y), -math.exp(3*n)*V(y[0])[1]/h(n, y)], (-9, 90), [FRZ*P/40, 0.], method="LSODA", rtol=1e-10, atol=1e-15, events=[rev, neg], max_step=.1)
    out[f"{f}:{x}"] = q = {"P": P, "result": "reversal" if len(s.t_events[0]) else "V<0 reached" if len(s.t_events[1]) else "still slow", "N_after_today": float(s.t[-1]), "phi_over_P": float(s.y[0, -1]/P)}; print(f, x, q, flush=True)
json.dump(out, open("v10_trap.json", "w"), indent=1, default=float)
