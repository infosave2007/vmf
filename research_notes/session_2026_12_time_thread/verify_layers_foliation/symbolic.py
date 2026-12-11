"""Foliation-lens symbolic checks (scratch). +--- , X=(dchi)^2/2, chi increasing timelike."""
import sympy as sp

# (1) covariant cuscuton EOM in a general metric: check via FLRW with lapse and via Schwarzschild-type static metric
t, r, th = sp.symbols('t r theta', positive=True)
mu2 = sp.symbols('mu2', positive=True)
V = sp.Function('V')
# generic spherically symmetric metric ds^2 = A dt^2 - B dr^2 - r^2 dOmega, chi = chi(t,r)
A = sp.Function('A')(t, r); B = sp.Function('B')(t, r)
chi = sp.Function('chi')(t, r)
g = sp.diag(A, -B, -r**2, -r**2*sp.sin(th)**2)
ginv = g.inv()
coords = [t, r, th, sp.Symbol('ph')]
sqrtg = sp.sqrt(A*B)*r**2*sp.sin(th)
dchi = [sp.diff(chi, c) for c in coords]
X = sp.Rational(1, 2)*sum(ginv[i, j]*dchi[i]*dchi[j] for i in range(4) for j in range(4))
# EOM from L = sqrtg(-mu2 sqrt(2X) - V): d_mu( sqrtg * dL/d(d_mu chi) ) - dL/dchi
pi_up = [-mu2*sum(ginv[m, n]*dchi[n] for n in range(4))/sp.sqrt(2*X) for m in range(4)]
eom = sum(sp.diff(sqrtg*pi_up[m], coords[m]) for m in range(4)) + sqrtg*sp.diff(V(chi), chi)
# u^mu = g^{mu nu} d_nu chi / sqrt(2X); theta = nabla_mu u^mu
u_up = [sum(ginv[m, n]*dchi[n] for n in range(4))/sp.sqrt(2*X) for m in range(4)]
theta = sum(sp.diff(sqrtg*u_up[m], coords[m]) for m in range(4))/sqrtg
res1 = sp.simplify(eom/sqrtg - (-mu2*theta + sp.diff(V(chi), chi)))
print('(1) EOM == -mu2*nabla.u + V\'  residual:', res1)
# FLRW check theta = 3H
a = sp.Function('a')(t)
c2 = sp.Function('c')(t)
gF = sp.diag(1, -a**2, -a**2, -a**2)
thF = sp.diff(a**3*1, t)/a**3
print('    FLRW theta for u=dt:', sp.simplify(thF - 3*sp.diff(a, t)/a))

# (3) Legendre map cuscuton V(chi) <-> F(K); repo bounce reconstruction, M=1 units (8piG=1), mu2=1
q, rc = sp.symbols('q rho_c', positive=True)
M = 1
alpha = sp.sqrt(sp.Rational(3, 4)/rc)
chi_q = (q + sp.sin(2*q)/2)/alpha
V_q = -rc*sp.cos(q)**4
K_q = sp.simplify(sp.diff(V_q, q)/sp.diff(chi_q, q))
print('(3) K(q)=V\'(chi)=', sp.simplify(K_q), ' K_max = alpha rc =', sp.simplify(alpha*rc), ' chi_m^2 =', sp.simplify((alpha*rc)**2))
F_q = K_q*chi_q - V_q
s = sp.symbols('s')
# low-density branch q in (pi/4, pi/2): q = (pi - asin s)/2, cos2q = -sqrt(1-s^2)
Fs = rc*((sp.pi/2)*s - s*sp.asin(s)/2 + (3 - 2*sp.sqrt(1-s**2) - (1-s**2))/4)
qs = (sp.pi - sp.asin(s))/2
print('    F(K) closed form residual (branch q>pi/4, s=0.3):', sp.N((F_q.subs(q, qs) - Fs).subs({s: sp.Rational(3, 10), rc: 7})))
Fnolin = sp.expand(Fs - rc*sp.pi*s/2)
print('    F minus linear (boundary) term, series in s:', sp.series(Fnolin, s, 0, 7))
# lambda_eff: L_ADM K^2 coeff -(M^2/2)lambda; F''(K) = 1/V''(chi)
x = sp.symbols('x', positive=True)
Vpp = 3*(2 - 1/x)/(4*M**2)
lam = 1 - 1/(M**2*Vpp)
print('    lambda_eff(x)=', sp.simplify(lam), '; G_cos/G=2/(3lam-1)=', sp.simplify(2/(3*lam - 1)))
H2 = rc*x*(1 - x)/3
print('    d(3H^2)/drho =', sp.simplify(sp.diff(3*H2, x)/rc))
# Friedmann from F(K) theory with lapse: 3M^2H^2 = rho + (K F'(K) - F) ; check KF'-F = V on solution
Fp = sp.diff(Fs, s)/(alpha*rc)   # dF/dK
print('    chi == F\'(K) residual:', sp.N((Fp - chi_q.subs(q, qs)).subs({s: sp.Rational(3, 10), rc: 7})))
