"""Independent DESI DR2 chi2 (own distances with massive-nu-free simple E(z), trapezoid on fine grid) + CAMB r_drag."""
import numpy as np, json, camb
from scipy.optimize import minimize
d=np.load('/home/user/vmf/verification/data/planck2018_plik_lite_lensing_desi_dr2.npz',allow_pickle=False)
z=d['desi_z']; val=d['desi_val']; qty=[str(q) for q in d['desi_qty']]; icov=np.linalg.inv(d['desi_cov'])
c=299792.458
def E(zz,om,w0,wa,h):
    orr=4.15e-5/h**2
    return np.sqrt(om*(1+zz)**3+orr*(1+zz)**4+(1-om-orr)*(1+zz)**(3*(1+w0+wa))*np.exp(-3*wa*zz/(1+zz)))
def chi2(om,hrd,w0=-1,wa=0,h=0.7):
    zg=np.linspace(0,2.4,24001); inv=1/E(zg,om,w0,wa,h)
    cum=np.concatenate([[0],np.cumsum(0.5*(inv[1:]+inv[:-1])*np.diff(zg))])
    pred=[]
    for zi,q in zip(z,qty):
        dm=c/(100*hrd)*np.interp(zi,zg,cum); dh=c/(100*hrd)/E(zi,om,w0,wa,h)
        pred.append({'DM_over_rs':dm,'DH_over_rs':dh,'DV_over_rs':(zi*dm*dm*dh)**(1/3)}[q])
    r=np.array(pred)-val
    return float(r@icov@r)
out={}
r=minimize(lambda x:chi2(x[0],x[1]),[0.3,101],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-9}); out['LCDM_free']=[r.fun,*r.x]
r=minimize(lambda x:chi2(x[0],x[1],-0.747415,-0.915113),[0.32,98],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-9}); out['f19pair_free']=[r.fun,*r.x]
for w0,wa in [(-0.752,-0.86),(-0.838,-0.62),(-0.667,-1.09),(-0.42,-1.75)]:
    r=minimize(lambda x:chi2(x[0],x[1],w0,wa),[0.32,98],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-9}); out[f'pair_{w0}_{wa}']=[r.fun,*r.x]
r=minimize(lambda x:chi2(x[0],x[1],x[2],x[3]),[0.33,97,-0.6,-1.2],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-9,'maxiter':20000,'maxfev':20000}); out['CPL_free_unbounded']=[r.fun,*r.x]
# hand-typed vs CAMB sound horizons
out['f109_lcdm_rd147.09']=chi2(0.3037,0.6817371*147.09,h=0.6817371)
out['f109_nvg_rd139.50']=chi2(0.302236,0.721483*139.50,h=0.721483)
# CAMB r_drag for LCDM f27c best fit (mnu as in repo? check sum mnu sensitivity)
res={}
for mnu in (0.06,0.0589,0.1):
    p=camb.CAMBparams(); p.set_cosmology(H0=68.17371,ombh2=0.02251,omch2=0.11833,mnu=mnu,tau=0.05728)
    b=camb.get_background(p); res[mnu]=(b.get_derived_params()['rdrag'],p.omegam)
out['camb_version']=camb.__version__; out['camb_rdrag_lcdm_by_mnu']={str(k):v for k,v in res.items()}
rd=res[0.06][0]; om=res[0.06][1]
out['lcdm_at_camb_rd']=chi2(om,0.6817371*rd,h=0.6817371)
out['lcdm_at_camb_rd_om0.3037']=chi2(0.3037,0.6817371*rd,h=0.6817371)
out['nvg_at_f27e_stored_rd139.4063']=chi2(0.302236,0.721483*139.4063,h=0.721483)
out['nvg_f19pair_at_model_point']=chi2(0.302236,0.721483*139.4063,-0.747415,-0.915113,h=0.721483)
# sensitivity: d chi2 / d r_d
out['dchi2_per_0.1Mpc_lcdm']=chi2(0.3037,0.6817371*147.19,h=0.6817371)-chi2(0.3037,0.6817371*147.09,h=0.6817371)
json.dump(out,open('v37_desi_own.json','w'),indent=1); print(json.dumps(out,indent=1))
