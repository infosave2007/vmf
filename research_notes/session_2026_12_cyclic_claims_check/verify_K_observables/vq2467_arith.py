# Verifier, Q2/Q4/Q6/Q7: arithmetic and small integrations (own code).
import json, sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from vq5_thawing import thaw, cpl_local
MPL = 2.435e18; T0 = 2.7255*8.617333e-14; GR = 106.75; GS0 = 3.909
out = {}
# ---- Q2 ----
Mstar = np.sqrt(1e-7)*MPL
Hb = lambda E: E**2/(np.sqrt(12)*MPL)
out['Q2'] = dict(Mstar_max_GeV=Mstar, Mstar_over_5=Mstar/5, window_orders=float(np.log10(Mstar/5/2.20e8)),
                 Eb_where_Hb_eq_Mstar=float(np.sqrt(np.sqrt(12)*MPL*Mstar)), Mstar_over_Hb_at_1e17=Mstar/Hb(1e17),
                 Mstar_if_alpha_1p6e_9=float(np.sqrt(1.6e-9)*MPL), Treh_max_if_alpha_1p6e_9=float(np.sqrt(1.6e-9)*MPL/5),
                 window_with_my_BBN_limit_orders=[float(np.log10(Mstar/5/1.05e10)), float(np.log10(Mstar/5/1.24e10))],
                 Hb_at_3p2e16=Hb(3.2e16), Treh_phase_diagram_2p15e15_over_Mstar=2.15e15/Mstar)
# ---- Q4 ----
As = 2.1e-9
def Vend_quarter(Ns, eps): return (As*4*np.pi**2*(1 - 3/eps)/(eps*Ns**2))**0.25*MPL
def Ns_needed(E, eps): return np.sqrt(As*4*np.pi**2*(1 - 3/eps)/eps)/(E/MPL)**2
out['Q4'] = dict(Mstar_over_Hb={str(E): Mstar/Hb(E) for E in (2.25e16, 3.2e16, 4.36e16)},
                 Hb={str(E): Hb(E) for E in (2.25e16, 3.2e16, 4.36e16)},
                 N_s_needed_eps50={str(E): float(Ns_needed(E, 50)) for E in (2.25e16, 3.2e16, 4.36e16)},
                 N_s_needed_eps50_without_1m3overeps={str(E): float(np.sqrt(As*4*np.pi**2/50)/(E/MPL)**2) for E in (2.25e16, 3.2e16, 4.36e16)},
                 Vend_quarter_for_Ns={str(n): float(Vend_quarter(n, 50)) for n in (0.05, 0.1, 0.2, 0.34, 0.5)},
                 band_edge_ratio=4.36/2.25, Ns_ratio=(4.36/2.25)**2)
# ---- Q6 ----
q6 = []
for lam in [0.255, 0.5, 0.582, 0.67, 1.0, 1.4]:
    T = thaw('exp', lam, n_extra=130 if lam < 0.4 else 45)
    n = np.linspace(T['n0'], T['n0'] + (130 if lam < 0.4 else 45), 200001)
    phi, p = T['sol'].sol(n); h2 = T['H2'](n, phi, p)
    rho = 0.5*h2*p*p + T['V'](phi); rho0 = rho[0]
    i = np.argmax(rho < 1e-3*rho0) if np.any(rho < 1e-3*rho0) else -1
    j = np.argmin(np.abs(n - T['n0'] - 19.59))
    q6.append(dict(lam=lam, efolds_until_rho_phi_drops_1e3=float(n[i] - n[0]) if i > 0 else None, analytic_ln1000_over_lam2=float(np.log(1e3)/lam**2),
                   field_excursion_in_19p59_efolds=float(phi[j] - phi[0]), analytic_lam_times_N=lam*19.59, w0=cpl_local(T)[0]))
out['Q6_exponential'] = q6
# plateau with cliff: V = exp(-lam phi) - exp((phi - phi_c)/0.2); duration of the dark-energy era from a = 0.772 (matter-DE equality) to V = 0
def dur(lam, pc):
    T = thaw('cliff', (lam, pc), n_extra=120)
    if T is None: return None
    n = np.linspace(T['n0'], T['n0'] + 120, 400001)
    phi, p = T['sol'].sol(n)
    k = np.argmax(phi > pc) if np.any(phi > pc) else -1      # V crosses zero close to phi_c
    return float(n[k] - T['n0'] + 0.259) if k > 0 else None
from scipy.optimize import brentq
cl = []
for lam in [0.255, 0.5, 0.67, 1.0, 1.4]:
    row = dict(lam=lam, duration_at_phi_c_10=dur(lam, 10.0), duration_at_phi_c_5=dur(lam, 5.0))
    try:
        pc = brentq(lambda x: dur(lam, x) - 19.85, 1.0, 40.0, xtol=1e-6)
        d1 = dur(lam, pc*1.01)
        row.update(phi_c_for_19p85=pc, duration_if_phi_c_plus_1pct=d1, T_w0=cpl_local(thaw('cliff', (lam, pc)))[0])
    except Exception as e:
        row.update(err=str(e))
    cl.append(row)
out['Q6_plateau_cliff'] = cl
# ---- Q7 ----
Treh = 1.01e12
N_hot_today = float(np.log((GR/GS0)**(1/3)*Treh/T0))
aL = (0.315/0.685)**(1/3)
def maxOm(zeq, r=0.685/0.315):
    aeq = 1/(1 + zeq); a = (aeq/(3*r))**0.25
    return 1/(1 + aeq/a + r*a**3), a
h = 0.6736
out['Q7'] = dict(sum_of_quoted_eras=6.43 + 48.82 + 8.00 + 19.85, quoted_DeltaN=82.5921, hot_era_quoted=48.82 + 8.00,
                 hot_era_from_Treh_to_today=N_hot_today, hot_era_from_Treh_to_DE_equality=N_hot_today + float(np.log(aL)),
                 hot_era_without_g_factor_to_DE_equality=float(np.log(Treh/T0) + np.log(aL)),
                 radiation_era_Treh_to_zeq_3402=float(np.log((GR/GS0)**(1/3)*Treh/T0/3403)), radiation_era_Treh_to_zeq_5729=float(np.log((GR/GS0)**(1/3)*Treh/T0/5730)),
                 matter_era_zeq3402_to_DE_eq=float(np.log(3403*aL)), matter_era_zeq5729_to_DE_eq=float(np.log(5730*aL)),
                 zeq_photons_only=0.315*h*h/2.473e-5, zeq_with_3_massless_nu=0.315*h*h/(2.473e-5*(1 + 0.2271*3.044)),
                 max_Omega_m_zeq_3402=maxOm(3402)[0], max_Omega_m_zeq_5729=maxOm(5729)[0],
                 zeq_giving_max_Omega_m_0p9953=float(brentq(lambda z: maxOm(z)[0] - 0.9953, 500, 20000)),
                 N_kin_quoted=6.43, N_kin_from_rho_c_to_Treh_instant=float(np.log((3.2e16**4/((np.pi**2/30)*GR*Treh**4))**(1/6))))
# r at CMB scales: P_t(k) = P_t(k_b) (k/k_b)^n_t with n_t = 2 eps/(eps-1) (ekpyrotic part), P_t(k_b) ~ 2 H_b^2/(pi^2 M_Pl^2)
fb = 5.18e9; fcmb = 0.05/(2*np.pi)*2.998e8/3.0857e22   # Hz for k = 0.05 /Mpc
Pb = 2*(Hb(3.2e16)/MPL)**2/np.pi**2
out['Q7']['r_cmb'] = {('eps=%g' % e): float(Pb*(fcmb/fb)**(2*e/(e - 1))/As) for e in (18, 50, 1e6)}
out['Q7']['f_cmb_Hz'] = fcmb
# GW contribution to N_eff versus T_reh (integral from vq1: 3.86e-9 .. 4.82e-9 at 1e12 GeV, scaling T^(-4/3))
out['Q7']['DeltaNeff_GW'] = {('T_reh=%g' % T): [float(I*(T/1e12)**(-4/3)/5.62e-6) for I in (3.86e-9, 4.82e-9)] for T in (1e12, 1e11, 3.5e10, 1.05e10)}
out['Q7']['Treh_for_DeltaNeff_0p06'] = [float(1e12*(I/(5.62e-6*0.06))**0.75) for I in (3.86e-9, 4.82e-9)]
# strain at the peak: Omega h^2 = (2 pi^2/3) f^2 h_c^2 / (H_0/h)^2
H100 = 3.2408e-18
out['Q7']['h_c_peak'] = {('%g GHz, %g' % (f/1e9, O)): float(np.sqrt(3*O/(2*np.pi**2))*H100/f) for f, O in ((20.8e9, 2.87e-9), (19.8e9, 4.78e-9), (5.18e9, 2.86e-10), (5.18e9, 2.23e-11))}
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
