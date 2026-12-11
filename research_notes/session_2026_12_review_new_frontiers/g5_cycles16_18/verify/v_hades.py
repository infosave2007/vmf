import json, numpy as np
d=json.load(open('/home/user/vmf/verification/data/hepdata_hades_ins1758156_fig3_excess.json'))
M=[];y=[];es=[];esy=[]
for v in d['values']:
    M.append(float(v['x'][0]['value']));yy=v['y'][0];y.append(float(yy['value']))
    e={x['label']:float(x['symerror']) for x in yy['errors']};es.append(e['Statistical']);esy.append(e['Systematic'])
M=np.array(M);y=np.array(y);es=np.array(es);esy=np.array(esy);et=np.hypot(es,esy)
print(len(M),M.min(),M.max())
def fit(pred,sel,err):
    w=1/err[sel]**2;A=np.sum(y[sel]*pred[sel]*w)/np.sum(pred[sel]**2*w);return np.sum((y[sel]-A*pred[sel])**2*w)
s20=(M>=0.224)&(M<=0.951); s23=M<=0.951
print('n20',s20.sum(),'n23',s23.sum())
for T in [0.0718,0.065,0.080]:
    b=M**1.5*np.exp(-M/T)
    print('Boltz T',T,'20tot',round(fit(b,s20,et),2),'23tot',round(fit(b,s23,et),2),'20stat',round(fit(b,s20,es),2))
# T free fit on 20 bins total err
Ts=np.linspace(0.05,0.1,501);c=[fit(M**1.5*np.exp(-M/T),s20,et) for T in Ts];i=np.argmin(c);print('bestT20',Ts[i],c[i])
c=[fit(M**1.5*np.exp(-M/T),s23,et) for T in Ts];i=np.argmin(c);print('bestT23',Ts[i],c[i])
# vacuum rho BW x Boltzmann (naive)
mr,G=0.775,0.149
for T in [0.0718]:
  bw=M**2*mr*G/((M**2-mr**2)**2+mr**2*G**2)*np.sqrt(M*T)*np.exp(-M/T)  # rough thermal weighting
  print('vac rho naive 20tot',round(fit(bw,s20,et),2),'23',round(fit(bw,s23,et),2))
# broad rho: width 400 MeV
for G2 in [0.3,0.45,0.6]:
  bw=M**2*mr*G2/((M**2-mr**2)**2+mr**2*G2**2)*M**1.5*np.exp(-M/0.0718)/M**2*M
  print('broad rho G',G2,'20tot',round(fit(bw,s20,et),2),'23',round(fit(bw,s23,et),2))
