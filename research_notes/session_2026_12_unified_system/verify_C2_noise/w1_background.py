"""Backgrounds: own search for P; release state from vbg and from h2core at two points; own integrator from the release to the bounce."""
from vn import *
import time
out = {}
for m, al in ((1e-14, 1e-20), (1e-11, 1e-10)):
    t0 = time.time(); U, I = solve_C(m, al); rel = release(U, I); d, n0 = tilt(U, I, rel); a = After(U, I, rel, d)
    r = dict(P=U.P, delta=d, n_s_without_delta=n0, N0=I["N0"], n_release=rel["n"], v_release_over_H0=rel["v"]/a.H0, H_release_over_H0=a.H1/a.H0, n_end_vbg=rel["nb_vbg"], n_end_own=a.nb, phase_vbg=rel["phi_end"], phase_own=a.phi_bounce, density_law_residual=a.law, T_over_H0=a.T/a.H0, k_l2_over_T=a.k2()/a.T, seconds=time.time()-t0)
    sys.path.insert(0, os.path.join(HERE, "..", "H2_one_action_cycle")); import h2core as h
    M, J = h.calibrate("pd_dovekie_d1", fit_P=True, chi0=.5, m=m, alpha=al, C=249., R0=QC*(E0/MPL)**4, P=43.4, B=1e-20, phi_b=1.309018009); c = M.cycle(1.309018009, .5, dense=True)
    q = dict((k, s) for k, s in c["segments"]); s = q["valley"]; ph = M.z_off[1]
    if s.y[0, -1] > ph:
        n = brentq(lambda n: s.sol(n)[0]-ph, s.t[0], s.t[-1]); v = s.sol(n)[1]*math.exp(-3*n)
    else: n = s.t[-1]; v = s.y[1, -1]*math.exp(-3*n)
    r["h2core"] = dict(P=M.p.P, n_release=n, v_release_over_H0=v/J["H0"], n_end=c["N_end"], phase=c["phase_end"], V_DE_ratio=M.p.V_DE/U.VDE)
    out[f"m={m:g},alpha={al:g}"] = r; print(json.dumps(r, indent=1), flush=True)
    json.dump(out, open("w1_background.json", "w"), indent=1, default=float)
