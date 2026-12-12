#!/usr/bin/env python3
"""Y3a: second-order action of two scalar fields with a non-canonical kinetic coupling in GR, flat gauge, derived with sympy.

L = sqrt(-g) [ R/2 - (dphi)^2/2 - W(phi) (dchi)^2/2 - V(phi, chi) ],  W = Omega^2.
ADM: h_ij = a^2 delta_ij (flat gauge), N = 1 + alpha, N_i = d_i beta, phi = phi0 + f, chi = chi0 + g; one plane wave cos(k x).
Result: L2 = (1/2) qd^T K qd + qd^T G q - (1/2) q^T M q with q = (f, g). Stored as sympy matrices in y3_coeffs.pkl.
Derived here from the action; no equation is taken from memory.
"""
import json
import pickle
import sympy as sp

x, k, eps = sp.symbols('x k epsilon', positive=True)
a = sp.Symbol('a', positive=True)
H, pd, cd = sp.symbols('H phidot chidot', real=True)
W, W1, W2 = sp.symbols('W W1 W2', real=True)                 # Omega^2 and its phi-derivatives on the background
V, Vp, Vc, Vpp, Vpc, Vcc = sp.symbols('V Vp Vc Vpp Vpc Vcc', real=True)
F, Fd, G_, Gd, Al, Be = sp.symbols('F Fd G Gd Al Be', real=True)

cx = sp.cos(k*x)
f, fd = eps*F*cx, eps*Fd*cx
g, gd = eps*G_*cx, eps*Gd*cx
al, be = eps*Al*cx, eps*Be*cx
N = 1 + al
bx, bxx = sp.diff(be, x), sp.diff(be, x, 2)
Nx_up = bx/a**2
Exx = H - bxx/a**2
Eyy = H
EE = Exx**2 + 2*Eyy**2 - (Exx + 2*Eyy)**2
Wfull = W + W1*f + W2*f**2/2
Vfull = V + Vp*f + Vc*g + Vpp*f**2/2 + Vpc*f*g + Vcc*g**2/2
kin_phi = (pd + fd - Nx_up*sp.diff(f, x))**2/N**2 - sp.diff(f, x)**2/a**2
kin_chi = (cd + gd - Nx_up*sp.diff(g, x))**2/N**2 - sp.diff(g, x)**2/a**2
Lden = a**3*(EE/(2*N) + N*(kin_phi/2 + Wfull*kin_chi/2 - Vfull))

L2 = sp.expand(sp.diff(Lden, eps, 2).subs(eps, 0)/2)
L2a = sp.expand(2*sp.integrate(L2, (x, 0, 2*sp.pi/k))*k/(2*sp.pi))
# background constraint: 3H^2 = phidot^2/2 + W chidot^2/2 + V
L2a = sp.expand(L2a.subs(V, 3*H**2 - pd**2/2 - W*cd**2/2))
sol = sp.solve([sp.diff(L2a, Al), sp.diff(L2a, Be)], [Al, Be], dict=True)[0]
Lr = sp.expand(sp.simplify(L2a.subs(sol)))
qd = [Fd, Gd]
q = [F, G_]
K = sp.Matrix(2, 2, lambda i, j: sp.simplify(sp.diff(Lr, qd[i], qd[j])))
Gm = sp.Matrix(2, 2, lambda i, j: sp.simplify(sp.diff(Lr, qd[i], q[j])))
M = sp.Matrix(2, 2, lambda i, j: sp.simplify(-sp.diff(Lr, q[i], q[j])))
chk = sp.simplify(Lr - (sum(K[i, j]*qd[i]*qd[j] for i in range(2) for j in range(2))/2 + sum(Gm[i, j]*qd[i]*q[j] for i in range(2) for j in range(2))
                        - sum(M[i, j]*q[i]*q[j] for i in range(2) for j in range(2))/2))
out = {'alpha_solution': str(sp.simplify(sol[Al])), 'K': str(K), 'G': str(Gm), 'M': str(M), 'decomposition_residual': str(chk)}
pickle.dump({'K': K, 'G': Gm, 'M': M}, open('y3_coeffs.pkl', 'wb'))
json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
