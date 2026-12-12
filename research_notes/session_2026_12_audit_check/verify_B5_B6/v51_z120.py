"""Verifier 5.1: own Z=120 mass model written from source lines (f10:85-135, f97:74-140, f106:59-88).
No repo imports. Vectorised over beta2 grid (different code path from repo loops)."""
import json, math
import numpy as np

T18 = [("294Og",118,176,11.81),("293Ts",117,176,11.18),("294Ts",117,177,11.07),("290Lv",116,174,11.00),
("291Lv",116,175,10.89),("292Lv",116,176,10.79),("293Lv",116,177,10.68),("287Mc",115,172,10.76),
("288Mc",115,173,10.65),("289Mc",115,174,10.52),("290Mc",115,175,10.41),("286Fl",114,172,10.35),
("287Fl",114,173,10.17),("288Fl",114,174,10.07),("289Fl",114,175,9.98),("284Nh",113,171,10.15),
("285Nh",113,172,10.01),("285Cn",112,173,9.32)]
DMA = 2.424915
B2 = np.linspace(-0.24, 0.34, 59)

def eld(Z, A, b):
    I = (A-2*Z)/A
    es = 17.94*(1-1.78*I*I)*A**(2/3); ec = 0.7053*Z*Z/A**(1/3)
    bs = 1+0.4*b**2-0.14*b**3+0.08*b**4; bc = 1-0.2*b**2+0.08*b**3-0.06*b**4
    e = es*(bs-1)+ec*(bc-1)
    x = Z*Z/A/48.8
    e = e - np.where(b>0.45, 9.5*max(0.0,x-0.72)*np.abs(b-0.45)**2.2*A**(2/3)*0.25, 0.0)
    return e

def shell(Z, N, b, c172):
    g = lambda x, w: np.exp(-(x/w)**2)
    sph = -3.8*g(Z-120,2.2)-2.4*g(Z-114,2.0)-4.2*g(N-184,4.2)-c172*g(N-172,3.2)
    pocket = -4.8*g(Z-110,5.5)*g(N-168,7.5)
    return sph*g(b,0.16)+pocket*g(b-0.22,0.11)-1.1*g(Z-120,4.0)*g(b+0.16,0.10)

def mass(Z, N, c172, keep_ld, cex=0.0):
    A = Z+N; I = (A-2*Z)/A
    ev = -15.68*A*(1-1.85*I*I); es = 17.94*A**(2/3)*(1-1.78*I*I)
    ec = 0.7053*Z*Z/A**(1/3)-0.78*Z*Z/A
    ep = -11.5/math.sqrt(A) if (Z%2==0 and N%2==0) else (11.5/math.sqrt(A) if (Z%2 and N%2) else 0.0)
    l = eld(Z,A,B2); s = shell(Z,N,B2,c172)
    i = int(np.argmin(l+s))
    return Z*7.28897+N*8.07132+ev+es+ec+ep+s[i]+(l[i] if keep_ld else 0.0) - cex*Z**(4/3)/A**(1/3), float(B2[i]), float(l[i])

def ev18(c172, keep_ld, cex=0.0):
    r=[]; tr=[]; te=[]
    for nm,Z,N,q in T18:
        d = mass(Z,N,c172,keep_ld,cex)[0]-mass(Z-2,N-2,c172,keep_ld,cex)[0]-DMA-q
        r.append(d); (tr if N<=174 else te).append(d)
    f=lambda v: float(np.sqrt(np.mean(np.square(v))))
    return dict(rms=f(r), train=f(tr), test=f(te), bias=float(np.mean(r)), ntrain=len(tr), ntest=len(te))

out={}
for c in (3.6,1.5,0.5,0.0):
    out[f"repo_conv_c172_{c}"]=ev18(c,False)
    out[f"ld_restored_c172_{c}"]=ev18(c,True)
r0 = (3/(4*math.pi*0.16))**(1/3)
cex = 0.75*(9/(4*math.pi**2))**(1/3)*1.4399645/r0
out["c_ex_MeV"]=cex
out["slater_repo_conv_c172_0.5"]=ev18(0.5,False,cex)
out["slater_ld_restored_c172_0.5"]=ev18(0.5,True,cex)
cs=np.round(np.arange(0,4.01,0.1),2)
sc=[(float(c),ev18(c,False)) for c in cs]
ba=min(sc,key=lambda t:t[1]["rms"]); bt=min(sc,key=lambda t:t[1]["train"])
out["scan_min_all"]=dict(c172=ba[0],**ba[1]); out["scan_min_train"]=dict(c172=bt[0],**bt[1])
# dropped LD term size
dl=[]
for nm,Z,N,q in T18:
    for (z,n) in ((Z,N),(Z-2,N-2)):
        m=mass(z,n,0.5,True); dl.append(m[2])
out["dropped_ld_term_range_MeV"]=[float(min(dl)),float(max(dl))]
# bias removed fraction as paper counts
b0=out["repo_conv_c172_0.5"]["bias"]; b1=out["slater_repo_conv_c172_0.5"]["bias"]
out["bias_removed_pct_repo_conv"]=100*(1-b1/b0)
json.dump(out,open("v51_z120.json","w"),indent=1)
for k,v in out.items(): print(k,v)
