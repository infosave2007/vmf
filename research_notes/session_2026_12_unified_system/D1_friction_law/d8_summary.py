"""Region of validity and table of corrections from the saved results; total rate as a function for the cosmology block."""
from dlib import *
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "verify_C4_joint_point"))
def gamma_total(m_GeV, alpha, M_N, U2, mnu=5e-11, channel="P", majorana=False, aligned=True):
    """GeV; m_GeV=m(phi). alpha=Gamma/m at M_N=0. Friction sqrt(F) Gamma d(delta)/dt in the chi equation, only for oscillations at frequency m(phi); zero below min(M_N) up to the listed remainder"""
    M = M_N; NN = alpha*m_GeV*beta(m_GeV, M); c = (2. if majorana else 1.)*(.25 if channel == "D" else 1.); nuN = c*alpha*m_GeV*U2*max(1-(M/m_GeV)**2, 0.)**2
    k = ((1. if majorana else 2.)*(mnu/M)**2 if aligned else U2**2) if channel == "P" else (U2*mnu/M)**2; return dict(NN=NN, nuN=nuN, nunu=k*alpha*m_GeV, total=NN+nuN+k*alpha*m_GeV)
if __name__ == "__main__":
    import own
    from d6_potential import V1, amax_loop
    L = {str(r["m"]): r for r in json.load(open("d6_loop.json"))["limits"]}; C = json.load(open("d5_cosmology.json"))[-1]; out = dict(region=[])
    for mc in (1e-14, 3.6e-14, 1.3e-13):
        mp = MPLU(mc); mG = MGEV(mc); b = beta(1, .25); r = dict(m=mc, m_GeV=mG, alpha_min_BBN=GBBN/mG/b)
        for maj in (False, True):
            k = "Majorana" if maj else "Dirac"; aT = 10**brentq(lambda q: math.log(own.Tdec(mc, 10**q*b)/mG*3), -30, -8); d = dict(loop_10pct=amax_loop(mp, maj=maj), loop_changes_fNL_by_10pct=amax_loop(mp, lim=.029, maj=maj), blocking_dN_0p1=C["alpha_where_blocking_changes_N_by_0p1"][str(mc)][k], T_below_m_over_3=aT, D_deltadot_below_f2=.25**2/PI*mp*(.5 if maj else 1.)); hi = min(d["loop_10pct"], d["blocking_dN_0p1"], aT); r[k] = dict(d, alpha_max=hi, decades=math.log10(hi/r["alpha_min_BBN"]))
        out["region"].append(r); print(json.dumps(slim(r)))
    # window of M_N: loop limit almost independent of M_N, blocking scales as alpha ~ beta^(3/2)... computed for three masses
    from d5_cosmology import point; import d5_cosmology as d5
    out["M_N_window"] = []
    for x in (.1, .25, .4, .45, .48):
        d5.BM = x; d5.B0 = beta(1, x); r = point(1e-14, 2.8e-20, laws=("local", "pauli")); out["M_N_window"].append(dict(M_N_over_m=x, beta=d5.B0, dN_blocking_at_alpha_2p8e_20=r["pauli_minus_local"]["dN"], alpha_min_BBN=GBBN/MGEV(1e-14)/d5.B0, loop_correction=V1(.5, 2.8e-20, MPLU(1e-14), bM=x))); print(out["M_N_window"][-1])
    # channel D at the jump of A: phase rate and energy at first order in M_N^2 (formal, outside of the effective theory)
    out["D_jump"] = []
    for mc, al in ((1e-14, 2.4e-23), (1e-14, 2e-20), (1.3e-13, 1.85e-21)):
        M = .25*MGEV(mc); f = 2*M/yuk(al); w = 6.8*MP/f*math.sqrt(2)*UNIT; out["D_jump"].append(dict(m=mc, alpha=al, f_GeV=f, theta_dot_GeV_step_width_1=w, over_MPl=w/MP, energy_fraction_first_order=w**3*M*M/6/PI/UNIT/EB**4, theta_dot_over_f=w/f))
    print(out["D_jump"]); out["example_total_rate"] = [dict(z=z, **gamma_total(z*2., 1e-20, .5, 1e-8)) for z in (1, .6, .4, .2, .01)]; save("d8_summary.json", out)
