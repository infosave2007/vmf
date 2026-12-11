import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
d=np.load('/home/user/vmf/verification/data/planck2018_plik_lite_lensing_desi_dr2.npz')
z=d['desi_z'];y=d['desi_val'];q=d['desi_qty'];C=np.linalg.inv(d['desi_cov'])
c=299792.458
def E(x,om,w0,wa,orad=8.5e-5):
    return np.sqrt(om*(1+x)**3+orad*(1+x)**4+(1-om-orad)*(1+x)**(3*(1+w0+wa))*np.exp(-3*wa*x/(1+x)))
def pred(om,hrd,w0,wa):
    out=[]
    for zi,qi in zip(z,q):
        DM=c/hrd*quad(lambda x:1/E(x,om,w0,wa),0,zi)[0]/100; DH=c/hrd/E(zi,om,w0,wa)/100
        out.append({'DM_over_rs':DM,'DH_over_rs':DH,'DV_over_rs':(zi*DM*DM*DH)**(1/3)}[str(qi)])
    return np.array(out)
def chi2(p,w0,wa): r=y-pred(p[0],p[1],w0,wa); return r@C@r
print(set(map(str,q)))
for lab,w0,wa in [("LCDM",-1,0),("F19 cuscuton CPL",-0.747415,-0.915113),("DESI DR2+CMB+DESY5 published",-0.752,-0.86)]:
    best=min((minimize(chi2,x0,args=(w0,wa),method='Nelder-Mead') for x0 in ([0.3,0.7*147],[0.33,0.68*147])),key=lambda r:r.fun)
    print(lab,"chi2=%.3f Om=%.4f h*rd=%.2f"%(best.fun,*best.x))
