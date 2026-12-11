import numpy as np,glob,sys
d=sys.argv[1]
for f in sorted(glob.glob(d+'/*.lmt')):
    try: a=np.loadtxt(f,comments='#')
    except Exception as e: print(f,'err',e); continue
    if a.ndim!=2 or a.shape[1]<3: print(f.split('/')[-1],'shape',a.shape); continue
    m,lo,hi=a[:,0],a[:,1],a[:,2]
    out=[]
    for mm in [0.15,0.35]:
        # interpolate lower/upper over rows whose mass bracket mm
        if mm<m.min() or mm>m.max(): out.append(f'{mm}: out of range [{m.min():.3g},{m.max():.3g}]'); continue
        i=np.argsort(m); lo_i=np.interp(mm,m[i],lo[i]); hi_i=np.interp(mm,m[i],hi[i])
        out.append(f'{mm} GeV: eps in [{lo_i:.2e},{hi_i:.2e}] excl')
    print(f.split('/')[-1],out)
