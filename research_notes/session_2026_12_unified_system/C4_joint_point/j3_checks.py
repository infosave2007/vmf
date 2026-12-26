"""Disagreements of builders and verifiers, own small calculations: graviton charge; source terms of the decay operator; loop potential of the singlet fermion; fermion blocking and production; reheating scale."""
from jlib import *
GEV0 = 2.1332e-42                                  # 100 km/s/Mpc in GeV
def graviton():
    U, I, o, tr = reference_track(49.1, edge=2.); out = {}
    for lab, kw in (("res .04 depth 100", {}), ("res .02 depth 100", dict(res=.02)), ("res .01 depth 100", dict(res=.01)), ("res .02 depth 300", dict(res=.02, D=300.)), ("res .02 depth 600", dict(res=.02, D=600.))):
        n = numbers(U, tr, KS, [(0., 1.)], tensor=True, **kw)[0]; out[lab] = charge(n)[0]
        for hi in (.8, 1.15): j = KS < 10**hi; out[lab+f" k<10^{hi}"] = charge(n[j], KS[j])[0]
        print(lab, out[lab], flush=True)
    return out
def source():
    """sqrt(F)(chi-A) O: constant part J of O shifts chi by J exp(-lnF/2)/m^2; at the end m falls to zero, adiabaticity ends at m_q=w_n"""
    rows = []
    for m, al in ((1e-15, 1e-20), (1e-14, 1e-20), (1e-13, 1e-20)):
        U, I, o, r = bg(m, al, full=True); N = Noise(U, I, r["delta"], r["N1"]); mG = r["m_GeV"]; H0G = I["h"]*GEV0; e = math.exp(-N.a.l0/2); c0 = .5*MPL
        N.rms(al); mq = N.wn*H0G; ared = math.exp(I["N0"]-N.a.n)
        y = math.sqrt(8*math.pi*al/math.sqrt(1-4/9)); Mf = mG/3; Jf = y*4*Mf**3/16/math.pi**2
        Gh = {0: 1e-9, 1: 3e-8, 2: 4e-4}[int(round(math.log10(m/1e-15)))]; mu = math.sqrt(al*mG/Gh)*(125.2**2-mG**2)/246.22; Jh = mu*246.22**2/2; rhom = 3*H0G**2*MPL**2*.3*ared**3; Jm = mu*.3*rhom/125.2**2
        rows.append(dict(m=m, alpha=al, m_GeV=mG, minus_lnF_release=-N.a.l0, m_where_adiabaticity_ends_GeV=mq, higgs_vacuum_shift_over_chi0_full_mass=Jh/mG**2*e/c0, cancellation_needed_at_full_mass=.05*c0*mG**2/e/Jh, cancellation_needed_at_end_of_adiabaticity=.05*c0*mq**2/e/Jh,
             scalar_yukawa_vacuum_shift=Jf/mG**2*e/c0, yukawa_cancellation_at_end=.05*c0*mq**2/e/Jf, ambient_matter_shift_at_full_mass=Jm/mG**2*e/c0, ambient_matter_shift_at_end_of_adiabaticity=Jm/mq**2*e/c0,
             pseudoscalar_y=y, fermion_production_energy_share_per_crossing=(y*mG*c0)**1.5*y*c0/4/math.pi**3/(mG*mG*c0*c0/2), y_chi_over_m_at_decay=y*math.sqrt(6)*al*MPL/mG,
             loop_no_log=4*(y*c0)**4/64/math.pi**2/(mG**2*c0**2/2), loop_with_log=4*(y*c0)**4/64/math.pi**2/(mG**2*c0**2/2)*(math.log((y*c0/mG)**2)-1.5))); print(rows[-1], flush=True)
    return rows
def loop_edge():
    f = lambda al, m, L: (lambda y: 4*(y*.5*MPL)**4/64/math.pi**2/(m*m*(.5*MPL)**2/2)*((math.log((y*.5*MPL/m)**2)-1.5) if L else 1))(math.sqrt(8*math.pi*al/math.sqrt(5/9)))
    return {f"{m:g} GeV": {("with_log" if L else "no_log"): 10**brentq(lambda q: math.log(max(f(10**q, m, L), 1e-300)/.1), math.log10(m*1e-24), math.log10(m*1e-16)) for L in (0, 1)} for m in (.2, 2., 20., 80.)}
if __name__ == "__main__":
    out = {"loop_edges_alpha": loop_edge()}; print(out); out["source"] = source(); out["graviton_charge_per_polarisation"] = graviton(); save("j3_checks.json", slim(out))
