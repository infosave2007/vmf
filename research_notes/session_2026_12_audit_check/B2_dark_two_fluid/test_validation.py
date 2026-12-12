#!/usr/bin/env python3
"""Validation of my_two_fluid.py: (1) Newtonian n=1 polytrope k2 -> 0.25991; (2) single fluid vs repo; (3) vacuum invariance."""
import math, json, time
import numpy as np
import my_two_fluid as tf

class Poly:
    """P = Kp * eps^2 (n=1), eps in MeV/fm^3"""
    def __init__(self, Kp): self.Kp=Kp; self.pmin=1e-300; self.pmax=1e300
    def __call__(self,p):
        if p<=0: return 0.0,0.0
        e=math.sqrt(p/self.Kp); return e, 1.0/(2*self.Kp*e)
class Off:
    pmin=1e300; pmax=1e300
    def __call__(self,p): return 0.0,0.0
out={}
# (1) weak-field polytrope: choose Kp so that R = sqrt(pi*Kp/(2*K_conv)) ~ 12 km (Newtonian: R^2 = pi K/(2G) for P=K rho^2)
Kp = 2*tf.K*12.0**2/math.pi
rows=[]
for ec in (1e-4, 1e-2, 1.0, 50.0, 150.0, 400.0):
    pc=Kp*ec*ec
    s=tf.solve_star(Poly(Kp), Off(), pc, 0.0, psurf_v=pc*1e-14, rmax=100.0)
    rows.append(dict(eps_c=ec, C=s['C'], k2=s['k2'], R=s['Rv'], M=s['M']))
    print(rows[-1])
out['polytrope_n1']=rows
vis=tf.VisibleEOS(); dark=tf.DarkEOS(3000.0)
t=time.time()
s=tf.star_at(vis,dark,1.36,0.0)
print('f=0 M=1.36:',{k:(round(v,5) if isinstance(v,float) else v) for k,v in s.items()}, time.time()-t)
out['single_fluid_1p36']=s
vis2=tf.VisibleEOS(own_derivative=True)
s2=tf.star_at(vis2,dark,1.36,0.0)
print('own-derivative variant Lambda', s2['Lambda'])
out['single_fluid_1p36_own_derivative']=s2
s14=tf.star_at(vis,dark,1.40,0.0); print('Lambda_1.4', s14['Lambda'], 'R', s14['Rv'])
out['single_fluid_1p40']=s14
json.dump(out,open('validation_results.json','w'),indent=1)
# (1b) low-compactness check through y(R): Newtonian n=1 value is (pi^2-9)/3 = 0.289868, k2_N=(2-y)/(2(y+3)) = 0.259909
rows=[]
for ec in (1e-2, 1.0, 400.0, 600.0):
    pc=Kp*ec*ec
    s=tf.solve_star(Poly(Kp), Off(), pc, 0.0, psurf_v=pc*1e-14, rmax=100.0)
    yN=s['yR']; rows.append(dict(eps_c=ec, C=float(s['C']), yR=float(yN), k2_newton_formula=float((2-yN)/(2*(yN+3))), k2_full=float(s['k2'])))
    print(rows[-1])
out['polytrope_n1_yR']=rows
json.dump(out,open('validation_results.json','w'),indent=1, default=float)
