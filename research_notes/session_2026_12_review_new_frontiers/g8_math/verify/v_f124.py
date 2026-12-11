# Independent 3D pseudospectral NS (convective form, full complex FFT), not using author code
import numpy as np, math, sys, time
def run(n,nu0,nu1,T=2.8,dt=0.008,amp=1.5):
    x=np.arange(n)*2*np.pi/n; X,Y,Z=np.meshgrid(x,x,x,indexing='ij')
    k=np.fft.fftfreq(n,1/n); KX,KY,KZ=np.meshgrid(k,k,k,indexing='ij'); K=[KX,KY,KZ]
    K2=KX**2+KY**2+KZ**2; iK2=np.where(K2>0,1/np.where(K2>0,K2,1),0)
    kc=n//3; dl=((abs(KX)<=kc)&(abs(KY)<=kc)&(abs(KZ)<=kc)).astype(float)
    F=np.fft.fftn; IF=lambda a: np.real(np.fft.ifftn(a))
    def P(v):
        kv=sum(K[i]*v[i] for i in range(3)); return np.array([(v[i]-K[i]*kv*iK2)*dl for i in range(3)])
    u0=np.array([amp*np.sin(X)*np.cos(Y)*np.cos(Z),-amp*np.cos(X)*np.sin(Y)*np.cos(Z),0*X])
    uh=P(np.array([F(c) for c in u0]))
    def grads(uh): return [[IF(1j*K[j]*uh[i]) for j in range(3)] for i in range(3)]
    def rhs(uh):
        u=[IF(uh[i]) for i in range(3)]; g=grads(uh)
        adv=np.array([F(sum(u[j]*g[i][j] for j in range(3))) for i in range(3)])
        r=-adv-nu0*K2*uh
        if nu1>0:
            S=[[0.5*(g[i][j]+g[j][i]) for j in range(3)] for i in range(3)]
            s2=sum(S[i][j]**2 for i in range(3) for j in range(3))
            r=r+np.array([sum(1j*K[j]*F(2*nu1*s2*S[i][j]) for j in range(3)) for i in range(3)])
        return P(r)
    def diag(uh):
        w=[IF(1j*(K[(i+1)%3]*uh[(i+2)%3]-K[(i+2)%3]*uh[(i+1)%3])) for i in range(3)]
        wm=np.sqrt(sum(c**2 for c in w)); u=[IF(uh[i]) for i in range(3)]
        return 0.5*np.mean(wm**2), wm.max(), 0.5*np.mean(sum(c**2 for c in u))
    N=int(round(T/dt)); ts=[];Om=[];Wi=[];E=[]
    for s in range(N+1):
        o,wi,e=diag(uh); ts.append(s*dt);Om.append(o);Wi.append(wi);E.append(e)
        if s==N: break
        k1=rhs(uh);k2=rhs(uh+0.5*dt*k1);k3=rhs(uh+0.5*dt*k2);k4=rhs(uh+dt*k3); uh=uh+dt/6*(k1+2*k2+2*k3+k4)
    Om=np.array(Om);Wi=np.array(Wi)
    return dict(Om0=Om[0],peakOm=Om.max(),tpk=ts[int(Om.argmax())],w0=Wi[0],peakW=Wi.max(),BKM=np.trapz(Wi,ts),E0=E[0],Eend=E[-1])
cases=[("classical 16^3",16,0.005,0,2.8,0.008),("NVG nu1=.008 16^3",16,0.005,0.008,2.8,0.008),
       ("plain nu0=.015",16,0.015,0,2.8,0.008),("plain nu0=.02",16,0.02,0,2.8,0.008),
       ("NVG 32^3",32,0.005,0.008,2.8,0.004),("classical 32^3",32,0.005,0,2.8,0.004),("classical 16^3 T=6",16,0.005,0,6.0,0.008)]
for lab,n,a,b,T,dt in cases:
    t0=time.time(); r=run(n,a,b,T,dt)
    print(f"{lab:22s} Om0={r['Om0']:.4f} peakOm={r['peakOm']:.4f} t_pk={r['tpk']:.2f} w0={r['w0']:.3f} peakW={r['peakW']:.3f} BKM={r['BKM']:.3f} E0={r['E0']:.4f} Eend={r['Eend']:.4f} ({time.time()-t0:.1f}s)",flush=True)
