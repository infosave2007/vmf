"""V7 continued. Coupling of delta to two light neutrinos for a Dirac N; smallest share of the neutrino mass made by a single Majorana N on the U^2 window found by D2; comparison of the broad regime with hep-ph/9807339 (energy about 0.1 h^2 q^(1/4), q^(1/4)=sqrt Q)."""
import os, json, math, mpmath as mp
mp.mp.dps = 60; HERE = os.path.dirname(os.path.abspath(__file__)); o = {}
def lin(U, a):
    """v^T dM v for the light Takagi vector at x=0, dM=i(N_R N_L + N_L N_R)"""
    A = mp.matrix([[a, U, 0], [U, 0, 1], [0, 1, 0]]); E, Q = mp.eigsy(A); i = min(range(3), key=lambda j: abs(E[j])); v = Q[:, i]; return abs(2*v[1]*v[2])
for U2 in ("1e-4", "1e-6"): U, a = mp.sqrt(mp.mpf(U2)), mp.mpf("1e-9"); o["Dirac_nunu_coupling_over_2U2_mnu_over_M_U2="+U2] = float(lin(U, a)/(2*U*U*a))
E = json.load(open(HERE+"/../D2_fermion_limits/summary.json"))["edges"]; r = []
for e in E:
    for f, w in e["U2_at_best"].items(): r.append(dict(m_GeV=e["m_GeV"], flavour=f, M_N=e["best_M"][f], U2_min=w[0], share=w[0]*e["best_M"][f]*1e9/.05))
o["share_smallest"] = min(r, key=lambda z: z["share"]); o["share_rows"] = r
Q = 100.; o["filled_sphere_energy_over_y2_sqrtQ"] = 2/(3*math.pi**2)*1.  # occupation 1/2, k_F=sqrt(Q) m, energy 2 y delta per pair, two spins, over y^2 rho
json.dump(o, open(HERE+"/v6b_checks.json", "w"), indent=0, default=float); print({k: v for k, v in o.items() if k != "share_rows"})
