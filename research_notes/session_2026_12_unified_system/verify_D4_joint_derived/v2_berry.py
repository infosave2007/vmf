"""V2, V3: Dirac N (N_R^c, N_L) with one light Majorana neutrino of mass a from another source, M_N=1, mixing U, coupling i x (x=y delta/M_N), one neutrino of momentum p and helicity s.
Hamiltonian of the Weyl fields: H=[[s p, M(x)^+],[M(x), -s p]], M symmetric 3x3. Light state: E(p,x).
(a) d2E/dx2 at x=0 against 2 U^2 a * a/E (mass of delta); (b) dE/dx=0; (c) force on delta when p changes slowly: F=-dp/dt * Omega, Omega=2 Im<d_p psi|d_x psi> with sign convention fixed by first order perturbation theory; prediction from the current of N_L: U^2 dv/dp. 50 digits."""
import json, os
import mpmath as mp
mp.mp.dps = 50; HERE = os.path.dirname(os.path.abspath(__file__)); I = mp.mpc(0, 1)
def Ham(p, x, a, U, s, th=0):
    M = mp.matrix(3, 3); M[0, 0] = a; M[0, 1] = M[1, 0] = U; M[1, 2] = M[2, 1] = 1+I*x; H = mp.matrix(6, 6); Md = M.H
    for i in range(3):
        H[i, i] = s*p; H[i+3, i+3] = -s*p
        for j in range(3): H[i, j+3] = Md[i, j]; H[i+3, j] = M[i, j]
    return H
def light(p, x, a, U, s):
    E, Q = mp.eighe(Ham(p, x, a, U, s)); k = [i for i in range(6) if E[i] > 0]; j = min(k, key=lambda i: E[i]); return E, Q, j
rows = []
for a, U2, p in (("1e-6", "1e-4", "3e-7"), ("1e-6", "1e-4", "1e-6"), ("1e-7", "1e-5", "5e-7")):
    a, U2, p = mp.mpf(a), mp.mpf(U2), mp.mpf(p); U = mp.sqrt(U2); m = a/(1+U2); v = p/mp.sqrt(p*p+m*m); r = dict(a=float(a), U2=float(U2), p=float(p))
    h = mp.mpf("1e-12"); e = [light(p, z*h, a, U, 1)[0:3] for z in (-1, 0, 1)]; e = [q[0][q[2]] for q in e]; r["linear"] = float((e[2]-e[0])/2/h/e[1]); r["curvature_over_2U2m2_over_E"] = float((e[2]-2*e[1]+e[0])/h**2/(2*U2*m*m/e[1]))
    dHx = (Ham(p, mp.mpf(1), a, U, 1)-Ham(p, mp.mpf(0), a, U, 1))
    for s in (1, -1):
        E, Q, j = light(p, mp.mpf(0), a, U, s); dHp = Ham(1, 0, 0, 0, s)-Ham(0, 0, 0, 0, s); el = lambda A, i, k: mp.fsum([mp.conj(Q[u, i])*A[u, w]*Q[w, k] for u in range(6) for w in range(6)])
        # psi=psi_j - i pdot sum_k |k><k|d_p j>/(E_k-E_j)..., <dH/dx> = pdot * 2 Im sum_k <j|dHx|k><k|dHp|j>/(E_j-E_k)^2
        Om = 2*mp.im(mp.fsum([el(dHx, j, k)*el(dHp, k, j)/(E[j]-E[k])**2 for k in range(6) if k != j])); r["force_over_U2_dv_dp_s=%+d" % s] = float(Om/(U2*m*m/(p*p+m*m)**mp.mpf("1.5")))
    rows.append(r); print(r, flush=True)
json.dump(rows, open(os.path.join(HERE, "v2_berry.json"), "w"), indent=0)
