"""Sizes of the other sources of noise in chi_0 for variant C."""
from nmodes import *
def hot_era(m, al):
    """bath made by the friction itself: maximum temperature and the kick of the same friction to chi before it oscillates"""
    U, I = point_C(m, al); o = U.cyc(I["phase"], .5, trace=True); hb = hbar(I["Eb"]); R0 = U.R0; fd, fl = o["field"], o["fluid"]; rows = []
    for n in np.linspace(fd.t[0], fd.t[-1], 1500):
        y = fd.sol(n); a3 = math.exp(3*n); F = math.exp(U.lnF(y[0])[0]); v, w = y[1]/a3, y[3]/a3/F; mm = U.mass(y[0])[0]; rho = v*v/2+F*w*w/2+U.V(y[0])[0]+F*mm*mm*y[2]**2/2+y[4]*math.exp(-4*n)+y[5]/a3
        rb = max(y[4]-R0, 0)*math.exp(-4*n); rows.append((n, U.H(rho), mm, (30*rb/math.pi**2/106.75/hb)**.25))
    i = [j for j, r in enumerate(rows) if r[2] > 0 and r[1] > r[2]]; Tm = max(r[3] for r in rows)
    nf = [(n, fl.sol(n)) for n in np.linspace(fl.t[0], fl.t[-1], 1500)]; Tm = max(Tm, max((30*max(z[2]-R0, 0)*math.exp(-4*n)/math.pi**2/106.75/hb)**.25 for n, z in nf))
    # P(k)=hbar k^3/2pi^2 int dN/H 2 Gamma T/a^3/(3H)^2, comoving k(l=2); noise integrated while H>m
    k = k_ell(I); q = 0.
    for a, b in zip(i[:-1], i[1:]): n, H, mm, T = rows[a]; q += (rows[b][0]-n)/H*2*al*mm*max(T, H)/math.exp(3*n)/9/H/H
    u = I["Eb"]**2/MPL; return dict(m=m, alpha=al, T_max_GeV=Tm*u, T_max_over_m=Tm/m, T_dec_GeV=tdec(al, m, I["Eb"]), kick_power_at_l2=hb*k**3/2/math.pi**2*q, kick_rms_over_chi0=math.sqrt(hb*k**3/6/math.pi**2*q)/.5)
if __name__ == "__main__":
    out = {"hot_era": [hot_era(*a) for a in ((1e-17, 1e-6), (1e-14, 1e-10), (1e-14, 1e-20), (1e-11, 1e-6), (1e-11, 1e-20))]}; [print(r) for r in out["hot_era"]]
    U, I = point_C(1e-14, 1e-20); o = U.cyc(I["phase"], .5, trace=True); rel = release(U, I, o); hb = hbar(I["Eb"]); kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458)
    keep = U.lnF; U.lnF = lambda p, dl=0.: (0., 0.); t = {f"l={l}": 8*float(chi_power(U, I, o, k_ell(I, l))) for l in (2, 100)}; t["pivot"] = 8*float(chi_power(U, I, o, kp)); U.lnF = keep
    out["relic_gravitational_waves"] = {"P_h": t, "remark": "no linear source for chi: h_ij d_i chi d_j chi needs two gradients. Relative change of the chi power is of order P_h"}
    k = k_ell(I); out["chi_quanta"] = {"energy_at_bounce": U.R0, "shot_noise_power_at_l2_order": k**3, "k_l2_at_bounce": k}
    T = T_at(I, rel["n"]); out["thermal_chi_pushes_phi"] = {"rho_thermal_one_scalar_over_phi_kinetic": math.pi**2/30*T**4*hb/(rel["v"]**2/2)}
    d = dN(U, I, names=("radiation",)); c = 2*U.chi0*d["N1"]*1.2*d["fNL_rad"]; out["second_order"] = {"dlnAs_dlnchi0": c, "mean_shift_of_N_per_rms2_(rms in chi0)": .6*d["fNL_rad"]*(d["N1"]*U.chi0)**2}
    q = U.lnF(rel["p"])[0]; out["size_of_chi_at_release"] = {"lnF": q, "rms_chi_vacuum_k_up_to_T_in_Mpl": math.sqrt(hb*T*T/8/math.pi**2*math.exp(-q)), "remark": "W is quadratic in A and C, so this large value is harmless there; it is not in B (n6_AB.json)"}
    for k_, v in out.items(): print(k_, v)
    json.dump(out, open("n5_other.json", "w"), indent=1, default=float)
