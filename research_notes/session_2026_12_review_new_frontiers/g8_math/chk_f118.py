"""Reviewer check F118: do the parameters printed in Paper38 (Cs=0.5, nu0=0.1, Lambda=1) reproduce t*=0.2234 and Z_max=50?"""
import math
from scipy.integrate import solve_ivp, quad
Cs,nu0,L=0.5,0.1,1.0
t_star=quad(lambda Z:1.0/(Cs*Z**2-nu0*Z-nu0/L**4*Z**2),5,math.inf)[0]
print("paper ODE p=0 from Z0=5: t* =",round(t_star,4))
ev=lambda t,y:1e8-y[0]; ev.terminal=True
for Z0 in (5,500):
    s=solve_ivp(lambda t,y:[Cs*y[0]**2-nu0*y[0]-nu0/L**4*y[0]**3],(0,200),[Z0],rtol=1e-9,events=ev)
    print("paper ODE p=1 Z0=",Z0," Z(200)=",round(s.y[0][-1],4))
print("paper formula Cs*Lam^4/nu0 =",Cs*L**4/nu0)
