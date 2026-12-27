"""Mass of delta from relic neutrinos and the linear coupling, for a Dirac N with three light Majorana neutrinos, complex mixing. Basis (nu1, nu2, nu3 in the flavour basis, N_R^c, N_L), C=1+e^{i th} x, x=y delta/M_N. 60 digits.
(a) |C| is all that matters: N_L enters only through C, its phase is removed by N_L -> e^{-i arg C} N_L, N_L is a singlet, so no anomaly and no other term changes. Test: masses AND moduli/phases of the light mixing matrix.
(b) coefficient of x^2: d^2 m_i/dx^2 = 2 m_i |sum_a U_ai conj(b_a)|^2 with b the direction of the mixing.
(c) light Dirac neutrinos: half of that. (d) breaking by a Majorana mass mu_L of N_L."""
import os, json, math, random
import mpmath as mp
mp.mp.dps = 60; HERE = os.path.dirname(os.path.abspath(__file__)); random.seed(5); out = {}
R = lambda: mp.mpf(random.random())
def pmns(d=mp.mpf("3.4")):
    s12, s23, s13 = map(mp.sqrt, (mp.mpf(".307"), mp.mpf(".546"), mp.mpf(".022"))); c12, c23, c13 = (mp.sqrt(1-s*s) for s in (s12, s23, s13)); e = mp.expj(d); return mp.matrix([[c12*c13, s12*c13, s13/e], [-s12*c23-c12*s23*s13*e, c12*c23-s12*s23*s13*e, s23*c13], [s12*s23-c12*c23*s13*e, -c12*s23-s12*c23*s13*e, c23*c13]])
U0 = pmns(); m0 = [mp.mpf("1e-14"), mp.mpf("8.6e-12"), mp.mpf("5e-11")]; PH = [mp.expj(6*R()) for _ in range(3)]
A0 = mp.matrix(3, 3)
for a in range(3):
    for b in range(3): A0[a, b] = mp.fsum([mp.conj(U0[a, i])*PH[i]*m0[i]*mp.conj(U0[b, i]) for i in range(3)])
def M5(x, b, th=mp.pi/2, muL=0):
    A = mp.matrix(5, 5)
    for i in range(3):
        for j in range(3): A[i, j] = A0[i, j]
        A[i, 3] = A[3, i] = b[i]
    A[3, 4] = A[4, 3] = 1+mp.expj(th)*x; A[4, 4] = muL; return A
def spec(A): E, Q = mp.eigh(A.H*A); z = sorted(range(5), key=lambda j: E[j]); return [mp.sqrt(abs(E[j])) for j in z], [[Q[a, j] for a in range(5)] for j in z]
h = mp.mpf("1e-10"); U2 = mp.mpf("1e-6")
for name, b in (("e", [1, 0, 0]), ("mu", [0, 1, 0]), ("tau", [0, 0, 1]), ("mixed, complex", [mp.mpf(".5"), mp.mpf(".5")*mp.expj(1), mp.sqrt(mp.mpf(".5"))*mp.expj(2)])):
    B = [mp.sqrt(U2)*z for z in b]; q = [spec(M5(s*h, B))[0] for s in (-1, 0, 1)]; w = [abs(mp.fsum([U0[a, i]*mp.mpc(b[a]) for a in range(3)]))**2 for i in range(3)]; w2 = [abs(mp.fsum([U0[a, i]*mp.conj(b[a]) for a in range(3)]))**2 for i in range(3)]
    d2 = [(q[2][i]-2*q[1][i]+q[0][i])/h**2/q[1][i]/2/U2 for i in range(3)]; out[name] = dict(linear=[float((q[2][i]-q[0][i])/2/h/q[1][i]) for i in range(3)], curvature_over_2U2=[float(z) for z in d2], weights=[float(z) for z in w], weights_conj=[float(z) for z in w2], sum_m_weight_eV=float(mp.fsum([d2[i]*m0[i] for i in range(3)])*1e9), loop_odd_part=None)
    x = mp.mpf(".3"); a, c = spec(M5(x, B)), spec(M5(-x, B)); lep = lambda S: [[abs(S[1][j][i]) for i in range(4)] for j in range(5)]; out[name]["largest_change_of_masses_under_sign"] = float(max(abs(u-v) for u, v in zip(a[0], c[0]))); out[name]["largest_change_of_mixing_moduli"] = float(max(abs(u-v) for p, r in zip(lep(a), lep(c)) for u, v in zip(p, r))); print(name, out[name], flush=True)
B = [0, 0, mp.sqrt(U2)]
for muL in ("1e-6", "1e-4"): q = [spec(M5(s*h, B, muL=mp.mpf(muL)*mp.expj(1)))[0] for s in (-1, 0, 1)]; out["mu_L="+muL] = dict(masses=[float(z) for z in q[1][:3]], linear=[float((q[2][i]-q[0][i])/2/h/q[1][i]) for i in range(3)], curvature_over_2U2=[float((q[2][i]-2*q[1][i]+q[0][i])/h**2/q[1][i]/2/U2) for i in range(3)]); print(muL, out["mu_L="+muL])
q = [spec(M5(s*h, B, th=mp.pi/2*mp.mpf(".9")))[0] for s in (-1, 0, 1)]; out["phase 81 degrees"] = dict(linear_over_2U2=[float((q[2][i]-q[0][i])/2/h/q[1][i]/2/U2) for i in range(3)]); print(out["phase 81 degrees"])
# light Dirac neutrinos: nu_L (a nu_R + mD N_R), N_L C N_R
def dir(x): A = mp.matrix([[mp.mpf("5e-11"), mp.sqrt(U2)], [0, 1+1j*x]]); return min(mp.sqrt(abs(e)) for e in mp.eigh(A.H*A)[0])
q = [dir(s*h) for s in (-1, 0, 1)]; out["Dirac light neutrino"] = dict(linear=float((q[2]-q[0])/2/h/q[1]), curvature_over_2U2=float((q[2]-2*q[1]+q[0])/h**2/q[1]/2/U2)); print(out["Dirac light neutrino"])
json.dump(out, open(os.path.join(HERE, "f1_symmetry.json"), "w"), indent=0)
