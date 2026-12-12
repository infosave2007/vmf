"""Verifier 5.6: own T=0 mean-field M*(n) with frozen Bridge8 parameters (equations from
thermal_response_bridge.py:499-510, dU/ds from :149-152), analytic Fermi integrals. Compared with the f72 proxy."""
import json, math
from scipy.optimize import fsolve
p={'W0':859.0,'lam_W':1.05,'M_N':939.0,'m_rho':775.3,'hbar_c':197.3269804,'g_W':1.0931315483119908,'q_phi':0.911059371362049,
'g_s_ch':9.663486695025624,'g_omega':12.207573350244255,'g_rho':9.965540120602624,'c2':2677.1475177254474,'b3':0.0026019428836486715,
'b4':-0.002479273864604333,'b6':1.7132267987396961e-09,'zeta_g':88.64685752272753,'Lambda_v':0.0360073772712234}
cLV=2*p['Lambda_v']*p['g_omega']**2*p['g_rho']**2; zA=p['zeta_g']*p['q_phi']**4
def ns1(n_fm3,M):
    if n_fm3<=0: return 0.0
    kF=(3*math.pi**2*n_fm3)**(1/3)*p['hbar_c']; EF=math.hypot(kF,M)
    return M/(2*math.pi**2)*(kF*EF-M*M*math.log((kF+EF)/M))
def mstar(n_fm3,xp):
    B=n_fm3*p['hbar_c']**3; D=(1-2*xp)*B
    def res(v):
        W,s,A0=v
        M=p['g_W']*W-p['g_s_ch']*s
        ns=ns1(n_fm3*(1-xp),M)+ns1(n_fm3*xp,M)
        rho0=-0.5*p['g_rho']*D/(p['m_rho']**2+cLV*A0*A0)
        Phi=p['g_s_ch']*s
        dU=p['g_s_ch']*(p['c2']*Phi+p['b3']*p['M_N']*Phi**2+p['b4']*Phi**3+p['b6']*Phi**5)
        return [(p['lam_W']*W*(W*W-p['W0']**2)+p['g_W']*ns-p['q_phi']**2*W*A0*A0)/1e8,
                (dU-p['g_s_ch']*ns)/1e7,
                ((p['q_phi']**2*W*W+zA*A0*A0+cLV*rho0*rho0)*A0-p['g_omega']*B)/1e8]
    g=[p['W0'],40.0*n_fm3/0.16*0.9,25.0*n_fm3/0.16]
    W,s,A0=fsolve(res,g,xtol=1e-13)
    r=res([W,s,A0]); assert max(abs(x) for x in r)<1e-8, r
    return (p['g_W']*W-p['g_s_ch']*s)/p['M_N']
proxy=lambda x:1/(1+0.61*x/(1+0.35*x))
rows=[]
print("vac M/M_N:", p['g_W']*p['W0']/p['M_N'])
for x in (0.05,0.1,0.154,0.211,0.3,0.49,0.6,0.8,1.0,1.5):
    n=x*0.16; kf=(3*math.pi**2*n)**(1/3)
    r=dict(n_over_n0=x,kF_pnm=kf,proxy=proxy(x),pnm=mstar(n,0.0),snm=mstar(n,0.5)); r["proxy_minus_pnm"]=r["proxy"]-r["pnm"]; rows.append(r)
    print({k:round(v,4) for k,v in r.items()})
# gap-relevant kF values in f72 grid
for kf in (0.2,0.4,0.6,0.8,0.85,0.9,1.0,1.2,1.4,1.55):
    n=kf**3/(3*math.pi**2); x=n/0.16
    r=dict(kF=kf,n_over_n0=x,proxy=proxy(x),pnm=mstar(n,0.0)); rows.append(r); print({k:round(v,4) for k,v in r.items()})
json.dump(rows,open("v56_mstar.json","w"),indent=1)
