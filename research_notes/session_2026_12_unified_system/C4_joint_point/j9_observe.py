"""Numbers for the observational part and widths of the fits at the centre point."""
from jclass import *
if __name__ == "__main__":
    out = {"forecast": {f: forecast(f, (.042, .1, .127, .2, .294, .35, .39)) for f in ("pd_d1", BASE, "pd_dovekie_d03")}}
    for f, v in out["forecast"].items(): print(f, {r: {a: round(b, 3) for a, b in q.items() if a.startswith("TT")} for r, q in v.items()}, v["0.127"]["D_ratio"], v["0.39"]["D_ratio"], flush=True)
    m, al = 1.7e-14, 1.4e-20; U, I, o, r = bg(m, al); d = dN(U, I); out["fNL_today"] = d["fNL_today"]; out["R_today"] = d["R_today"]
    pf = r["phi_freeze"]; V, Vp = U.V(pf); ph = U.cyc(I["phase"], U.chi0, stopH=I["H0"])["phi_stop"]; V2, Vp2 = U.V(ph); dphi = 2*math.sqrt(6)*r["r_shift"]; out["dark_energy_fluctuation"] = dict(dphi_per_zeta=-dphi, dlnV_dphi_today=Vp2/V2, dlnrho_de_rms=abs(Vp2/V2)*dphi*math.sqrt(2.1e-9)); 
    S = spec(2.); kp = I["H0"]*math.exp(I["N0"])*PIV/(I["h"]/2997.92458); dl = r["delta"]; sl = (S.ns(kp, dl+1e-4, r["P"])-S.ns(kp, dl-1e-4, r["P"]))/2e-4; sP = (S.f(kp, dl, r["P"]+.05)-S.f(kp, dl, r["P"]-.05))/.1; out["widths"] = dict(m=m, alpha=al, P=r["P"], C=r["C"], delta=dl, dns_ddelta=sl, delta_window_for_ns_0p004=.004/abs(sl), dlnAs_ddelta=(S.f(kp, dl+1e-4, r["P"])-S.f(kp, dl-1e-4, r["P"]))/2e-4, dlnAs_dP=sP, B=U.B, VDE=U.VDE, ns_without_fit=S.ns(kp, 0., r["P"]))
    # freeze point against P at fixed charge: how far P may move
    g = lambda P: early(FITS[BASE], P, m, al, r["R0_over_hbar"]*HB(2.2e16), .5, I["phase"], 2.2e16, {**SHAPES[MAIN], "C": r["C"]})[0]["phi_freeze"]*40/P; out["widths"]["freeze_point_40phi_over_P"] = {f"{x:+.1f}": g(r["P"]+x) for x in (-1., -.3, 0., .3, 1.)}
    rows = []; G0 = 2.348e-13
    for T, g_ in ((.0052, 10.75), (.0103, 10.75), (.1, 17.), (.77, 72.), (2.4, 80.)):
        a = G0/T*(3.91/g_)**(1/3); H = math.sqrt(math.pi**2*g_/90)*T*T/MPL; k = a*H*1.5637e38; rhoM = .3*2.775e11*.6736**2; rows.append(dict(T_dec_GeV=T, k_reh_per_Mpc=k, f_Hz=a*H*1.5193e24/2/math.pi, mass_in_that_scale_Msun=4*math.pi/3*rhoM*(math.pi/k)**3))
    out["reheating_scale"] = rows; out["graviton_peak_frequency_Hz"] = .8*MASS(1., 2.2e16)*math.exp(-r["N0"])*1.5193e24/2/math.pi; out["omega_gw_h2"] = 5.6e-6*r["dNeff_gravitons_max"]
    print({k: v for k, v in out.items() if k != "forecast"}); save("j9_observe.json", slim(out))
