import sys; sys.path.insert(0,'.')
import k2_halo as K, k1_kinetic as k, json
out=[]
for nq,eps,nb,lc in ((200,.05,None,2.4),(400,.05,None,2.4),(200,.015,None,2.4),(400,.015,None,2.4),(200,.05,3.,2.4),(200,.05,None,1.)):
    k.LC=lc; old=k.NB
    if nb: k.NB=nb
    o=K.go(1400,10,0,2.,nq=nq,eps=eps,nmax=60000); k.NB=old; import numpy as np
    I=[np.argmin(abs(np.log(np.array(o["t_over_tau"])/z))) for z in (1e-5,1e-4,1e-2,.1,1,100)]; r=dict(nq=nq,eps=eps,n_b=nb or old,log_c=lc,M=[round(o["M"][i],2) for i in I],x_E=[round(o["x_E"][i],3) for i in I],dE=round(o["dE_rel"],3)); out.append(r); print(r,flush=True)
json.dump(out,open("k2_convergence.json","w"),indent=0)
