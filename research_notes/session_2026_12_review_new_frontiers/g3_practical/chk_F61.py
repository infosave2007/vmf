"""Reviewer check F61: is the cuscuton damper anything beyond a saturated D-term / equal-actuator comparison?"""
import math, sys, numpy as np
sys.path.insert(0, "verification")
import nvg_frontier61_tokamak_disruption_cuscuton_control_audit as f61

def sim(mode, umax_lim):
    dt=0.0002; n=int(0.25/dt); g=30.0; kp=4500.0; kd=120.0; vc=0.35
    z=0.003; v=0.02
    def ctrl(zc,vcur,t):
        spike=4.5 if 0.050<=t<0.052 else 0.0
        vm=vcur+spike
        if mode=="clampD":   # hard-clip derivative term only, same scale k_d*v_c
            ud=float(np.clip(-kd*vm,-kd*vc,kd*vc)); u=-kp*zc+ud
        elif mode=="hardclamp":
            u=-kp*zc-kd*vm
        elif mode=="cusc":
            u=-kp*zc-(kd*vm)/math.sqrt(1+(vm/vc)**2)
        elif mode=="median":  # trivial outlier rejection: hold last good v if |v|>1 m/s
            u=-kp*zc-kd*(vcur if abs(vm)<1.0 else 0.0)
        return float(np.clip(u,-umax_lim,umax_lim)), (6.0 if 0.048<=t<0.058 else 0.0)
    zs=[];us=[]
    for i in range(n):
        t=i*dt; u0,_=ctrl(z,v,t); zs.append(z); us.append(u0)
        def d(zc,vv,tc):
            u,df=ctrl(zc,vv,tc); return vv, g*g*zc+u+df
        k1=d(z,v,t);k2=d(z+.5*dt*k1[0],v+.5*dt*k1[1],t+.5*dt);k3=d(z+.5*dt*k2[0],v+.5*dt*k2[1],t+.5*dt);k4=d(z+dt*k3[0],v+dt*k3[1],t+dt)
        z+=dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); v+=dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    zs=np.array(zs);us=np.array(us);t=np.arange(n)*dt;m=t>=0.048
    return dict(post_disp_mm=round(1e3*np.abs(zs[m]).max(),3), peak_u=round(np.abs(us).max(),1), E=round(float(np.sum(us[m]**2)*dt),2))
for lim in (110.0,165.0):
    for mode in ("hardclamp","cusc","clampD","median"):
        print(f"u_max={lim:5.0f} {mode:10s}", sim(mode,lim))
