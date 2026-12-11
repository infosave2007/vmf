import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.linalg import expm
sys.path.insert(0, '.')
from lindblad_reservoir import liouvillian, run
# 1) steady state vs textbook p_e = (Om^2/4)/(Delta^2+Gam^2/4+Om^2/2)
for om, d in [(2, .5), (0.4, 0.5), (3, -1.0)]:
    P = expm(liouvillian(om, 1, d) * 200); rho = P @ np.array([1, 0, 0, 0], complex)
    print('ss', om, d, rho[3].real, (om**2/4)/(d**2+0.25+om**2/2))
# 2) Rabi flop closed atom resonant: p_e = sin^2(Om t/2)
P = expm(liouvillian(2.0, 0, 0) * 0.7); print('rabi', (P @ [1,0,0,0])[3].real, np.sin(0.7)**2)
# 3) author's Bloch generator (copied matrix form only to compare conventions) vs my Lindblad, random sequence
def bloch(om, g, d):
    g2 = g/2; return np.array([[-g2, d, 0, 0], [-d, -g2, -om, 0], [0, om, -g, -g], [0, 0, 0, 0.]])
r = np.random.default_rng(1)
s = np.array([0, 0, -1, 1.]); rho = np.array([1, 0, 0, 0], complex); md = 0
for _ in range(500):
    om = r.uniform(-1, 3); 
    s = expm(bloch(om, 1, .5) * .1) @ s; rho = expm(liouvillian(om, 1, .5) * .1) @ rho
    md = max(md, abs(0.5*(1+s[2]) - rho[3].real))
print('author-vs-lindblad max |dp_e| over 500 random nodes (Delta=+0.5):', md)
s = np.array([0, 0, -1, 1.]); rho = np.array([1, 0, 0, 0], complex); md = 0
for _ in range(500):
    om = r.uniform(-1, 3)
    s = expm(bloch(om, 1, .5) * .1) @ s; rho = expm(liouvillian(om, 1, -.5) * .1) @ rho
    md = max(md, abs(0.5*(1+s[2]) - rho[3].real))
print('same with my Delta=-0.5:', md)
# 4) solve_ivp on the density-matrix ODE directly (no expm) for a mask-driven sequence
def rhs(t, y, om):
    return (liouvillian(om, 1, .5) @ (y[:4] + 1j*y[4:])).view(complex) if False else np.r_[(liouvillian(om,1,.5)@(y[:4]+1j*y[4:])).real,(liouvillian(om,1,.5)@(y[:4]+1j*y[4:])).imag]
y = np.r_[1,0,0,0,0,0,0,0.]; rho = np.array([1,0,0,0],complex); md=0
for _ in range(300):
    om = r.uniform(-1,3)
    y = solve_ivp(rhs, (0, .1), y, args=(om,), rtol=1e-11, atol=1e-13, method='DOP853').y[:, -1]
    rho = expm(liouvillian(om,1,.5)*.1) @ rho; md = max(md, abs(y[3]-rho[3].real))
print('solve_ivp vs expm max |dp_e|:', md, ' trace', y[0]+y[3])
