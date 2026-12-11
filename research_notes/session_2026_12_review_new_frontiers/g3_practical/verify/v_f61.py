"""Independent re-implementation of F61 VDE toy: ddot z = g^2 z + u + d. Equal actuator limits."""
import math, numpy as np
g2=900.; kp=4500.; kd=120.; vc=0.35; dt=2e-4; N=1250
def run(law, lim):
    z,v=0.003,0.02; zs=[];us=[]
    def u_of(z,v,t):
        vm=v+(4.5 if 0.05<=t<0.052 else 0.0)
        if law=='lin': u=-kp*z-kd*vm
        elif law=='clamp': u=-kp*z-kd*vm
        elif law=='cus': u=-kp*z-kd*vm/math.sqrt(1+(vm/vc)**2)
        elif law=='Dclip': u=-kp*z-max(-kd*vc,min(kd*vc,kd*vm))
        elif law=='reject': u=-kp*z-kd*(0.0 if abs(vm)>1.0 else vm)
        return u if lim is None else max(-lim,min(lim,u))
    def f(z,v,t): return v, g2*z+u_of(z,v,t)+(6.0 if 0.048<=t<0.058 else 0.0)
    for i in range(N):
        t=i*dt; zs.append(z); us.append(u_of(z,v,t))
        a=f(z,v,t); b=f(z+.5*dt*a[0],v+.5*dt*a[1],t+.5*dt); c=f(z+.5*dt*b[0],v+.5*dt*b[1],t+.5*dt); d=f(z+dt*c[0],v+dt*c[1],t+dt)
        z+=dt/6*(a[0]+2*b[0]+2*c[0]+d[0]); v+=dt/6*(a[1]+2*b[1]+2*c[1]+d[1])
    zs=np.array(zs);us=np.array(us);m=np.arange(N)*dt>=0.048
    return 1e3*abs(zs[m]).max(), abs(us).max(), (us[m]**2).sum()*dt
for law,lim in (('lin',None),('clamp',110),('cus',165),('cus',110),('clamp',165),('Dclip',110),('reject',110),('Dclip',165)):
    zmax,umax,E=run(law,lim); print(f"{law:6s} lim={lim}: post-ELM |z|max={zmax:.3f} mm, peak u={umax:.1f}, E={E:.2f}")
