"""Smallest total charge R0/hbar at the bounce that still gives a closing variant C, for each of the ten fits (m=1e-15, alpha=1e-19).
P(R0) does not depend on the late parameters; closing is tested by the release of phi from rest at the freeze point: it closes if phi reaches the point where V changes sign (about 6 before P); a trapped phi stops in the last minimum of the plateau near 0.87 P.
A first version ran whole cycles (slow for trapped fields); it gave 0.0284, 0.0346, 0.0554 for pd_d03, pd_pantheonplus_d1, pd_pantheonplus_d03 and <0.0125 for pd_d1."""
from cfit import *
RG = [.012, .02, .0316, .045, .065, .1, .3, 1., 3., 10., 30., 115., 1000., 1e4]; HBC = HB(2.2e16)
PP = [53.27, 52.51, 51.76, 51.13, 50.46, 49.63, 47.46, 45.02, 42.76, 40.27, 38.00, 35.22, 30.74, 25.97]     # c5_old log: fitP at m=1e-15, alpha=1e-19
def closes(st, P):
    U, I = vbg.tune(st, chi0=.5, m=1e-15, al=1e-19, R0=float(np.exp(np.interp(-P, [-p for p in PP], np.log(RG))))*HBC, P=P, C=249., fitm=False, phase=1.30907, **SHAPES[MAIN]); x0 = I["x0"]; R, M = I["orr"]*x0, I["om"]*x0
    def H(n, y): K = (y[1]*math.exp(-3*n))**2/2; return U.H(K+U.V(y[0])[0]+R*math.exp(-4*n)+M*math.exp(-3*n))
    def f(n, y): h = max(H(n, y), 1e-6*I["H0"]); return [y[1]*math.exp(-3*n)/h, -math.exp(3*n)*U.V(y[0])[1]/h]
    b = lambda n, y: y[1]
    c = lambda n, y: U.V(y[0])[0]              # V turns negative: the fall has begun
    b.terminal = c.terminal = True; b.direction = -1
    r = solve_ivp(f, (-9, 80), [FRZ*P/40, 0.], method="LSODA", rtol=1e-9, atol=1e-14, events=[b, c], max_step=.2); return bool(len(r.t_events[1])), float(r.t[-1]), float(r.y[0, -1])
if __name__ == "__main__":
    out = {"graviton_part": 2*Q1T, "R0": RG, "P": PP, "fits": {}}
    for n, st in FITS.items():
        a, b = 49., 54.                                # P
        if not closes(st, a)[0]: out["fits"][n] = "does not close at P=49"; print(n, "?"); continue
        if closes(st, b)[0]: P = b
        else:
            for _ in range(9): c = (a+b)/2; a, b = (c, b) if closes(st, c)[0] else (a, c)
            P = a
        q = float(np.exp(np.interp(-P, [-p for p in PP], np.log(RG)))); out["fits"][n] = {"P_max": P, "min_R0_over_hbar": q, "closes_at_upper_edge_of_scan": P == 54., "e_folds_to_fall_at_P=49.5": closes(st, 49.5)[1]}; print(n, out["fits"][n], flush=True)
    json.dump(out, open(HERE/"c5_threshold.json", "w"), indent=1)
