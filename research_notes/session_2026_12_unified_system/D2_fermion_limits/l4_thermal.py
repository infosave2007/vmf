"""Does N thermalise, does the bath touch the condensate, what is left. delta-dominated era: H=rho_r/(1.2 Gamma M^2). Rates are order-of-magnitude, from memory: active neutrino rate 10 G_F^2 T^5, thermal potential, mixing in the medium U^2/(1+2pV/M^2)^2."""
import json, os
from edges import *
HERE = os.path.dirname(os.path.abspath(__file__))
def Hm(T, G): return np.maximum(np.pi**2/30*gs(T)*T**4/(1.2*G*MPL**2), Hr(T))
def med(T, M): p = 3.15*T; V = 8*math.sqrt(2)/3*GF*p*T**4*(7*math.pi**2/120/MZ**2+7*math.pi**2/60/MW**2); return 1/(1+2*p*V/M**2)**2
def run(m, al, M):
    G = al*m; Td = math.exp(T_dec(G)); Tmax = float(brentq(lambda l: math.log(Hm(math.exp(l), G)/m), -8, 40)); Tm = math.exp(Tmax); T = np.geomspace(Td, max(min(Tm, 100.), 1.01*Td), 800); lT = np.log(T)*8/3
    rate = 10*GF**2*T**5*med(T, M)*np.minimum(1, np.exp(-np.maximum(M/T-3, 0))); J = float(np.trapezoid(rate/Hm(T, G), lT)); y2 = 8*math.pi*al/beta(m, M); Ta = np.geomspace(max(Td, 1e-4), Tm, 800); la = np.log(Ta)*8/3
    fr = y2*Ta**2/m**2/6; g = 1.*10*GF**2*np.minimum(Ta, 100.)**5*med(np.minimum(Ta, 100.), M)      # U^2=1 here
    scat = float(np.trapezoid(fr*g/Hm(Ta, G), la)); y4 = float(np.trapezoid(y2**2*Ta**3/m**2/(8*math.pi)/Hm(Ta, G), la)); above = Ta > m
    inv = float(np.trapezoid((G*m/Ta/Hm(Ta, G))[above], la[above])) if above.sum() > 1 else 0.; rq = float(np.max(np.where(above, G*m/Ta/Hm(Ta, G)*np.pi**2/30*Ta**4/(3*Hm(Ta, G)**2*MPL**2), 0)))
    return dict(m=m, alpha=al, M_N=M, T_dec_GeV=Td, T_max_formal_GeV=Tm, U2_thermalises_above=1/J, coupling_y=math.sqrt(y2), friction_from_N_scattering_over_H_for_U2_1em5=scat*1e-5, y4_scattering_over_H=y4, damping_above_T_eq_m_over_H=inv, thermal_delta_quanta_energy_over_condensate_max=rq, delta_thermal_mass2_over_m2_at_Tmax=y2*Tm**2/6/m**2, y_chi0_over_m=math.sqrt(y2)*CH0/m, T_dec_over_M_N=Td/M)
if __name__ == "__main__":
    out = []
    for m in (1., 2., 5., 10., 25., 78.):
        for al in (2*a_lo(m), min(a_loop(m, .3*m), a_T(m))): out.append(run(m, al, .4*m)); print({k: "%.2g" % v for k, v in out[-1].items()})
    json.dump(out, open(os.path.join(HERE, "l4_thermal.json"), "w"), indent=0)
    for m in (.5, 1, 2, 5, 10, 25, 78): print(m, "alpha lo %.3g had/main %.3f T<m/3 %.3g loop(0.2,0.45) %.3g %.3g" % (a_lo(m), Ghad(m)/GMIN, a_T(m), a_loop(m, .2*m), a_loop(m, .45*m)))
