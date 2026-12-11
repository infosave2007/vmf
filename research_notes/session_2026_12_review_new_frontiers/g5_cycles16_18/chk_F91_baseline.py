"""Independent baselines on HADES HEPData ins1758156 Fig.3 (acceptance-corrected excess).
Compare to F91 NVG chi2 = 10.14 (20 bins, stat+syst), 26.70 (23 bins), 44.13 (20 bins stat-only)."""
import json, math, numpy as np
from scipy.optimize import minimize_scalar
d = json.load(open('/home/user/vmf/verification/data/hepdata_hades_ins1758156_fig3_excess.json'))
M=[];Y=[];ES=[];ET=[]
for r in d['values']:
    m=float(r['x'][0]['value'])*1000; y=float(r['y'][0]['value'])
    st=sy=0
    for e in r['y'][0]['errors']:
        if 'stat' in e['label'].lower(): st=float(e['symerror'])
        else: sy=float(e['symerror'])
    M.append(m);Y.append(y);ES.append(st);ET.append(math.hypot(st,sy))
M,Y,ES,ET=map(np.array,(M,Y,ES,ET))
def chi2_norm(y,e,p):
    w=1/e**2; A=np.sum(y*p*w)/np.sum(p*p*w); return float(np.sum((y-A*p)**2*w))
def boltz(m,T): return m**1.5*np.exp(-m/T)
def rho_bw_thermal(m,T,mr=775.,G=150.):
    # vacuum rho spectral function x Boltzmann (simple VMD thermal rate, no medium)
    s=m*m; return (m**1.5*np.exp(-m/T))*(mr**2*G**2/((s-mr**2)**2+mr**2*G**2))*(mr**2/s) + 0*m
def broad_rho(m,T,G=400.): return rho_bw_thermal(m,T,775.,G)
sets={'20bins_225_950':(M>=220)&(M<=980),'23bins_140_950':(M>=130)&(M<=980)}
for name,msk in sets.items():
    m,y,es,et=M[msk],Y[msk],ES[msk],ET[msk]
    print(name, 'N=',msk.sum())
    for lab,f in [('Boltzmann T=71.8 (HADES fit, fixed)',lambda m:boltz(m,71.8)),
                  ('Boltzmann T=65',lambda m:boltz(m,65.)),
                  ('Boltzmann T=80',lambda m:boltz(m,80.)),
                  ('vacuum rho BW(150) x Boltz T=70',lambda m:rho_bw_thermal(m,70.)),
                  ('broad rho BW(400) x Boltz T=70',lambda m:broad_rho(m,70.))]:
        print(f'   {lab:40s} chi2(tot)={chi2_norm(y,et,f(m)):7.2f}  chi2(stat)={chi2_norm(y,es,f(m)):8.2f}')
    r=minimize_scalar(lambda T:chi2_norm(y,et,boltz(m,T)),bounds=(30,200),method='bounded')
    print(f'   Boltzmann best T={r.x:.1f}  chi2(tot)={r.fun:.2f} (2 params)')
print('NVG (F91): 20 bins tot 10.14 | stat 44.13 | 23 bins tot 26.70 ; Brown-Rho: 21.63 | 36.62 | 22.28')
