"""Fair rate-distortion check of F50 claims (equal-MSE / equal-bytes comparisons)."""
import importlib.util, sys, numpy as np
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("f50","/home/user/vmf/verification/nvg_frontier50_bounce_compression_rd_and_lossless_audit.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(42); n=65536
T=[]
for k in range(10):
    sig=float(10**rng.uniform(-2,-1.3)); T.append(rng.normal(0,sig,n).astype(np.float32))
for k in range(2):
    t=rng.normal(0,0.025,(n//64,64))
    for b in range(t.shape[0]):
        if b%3==0:
            j=int(rng.integers(0,64)); t[b,j]=float(rng.choice([-1.,1.]))*float(rng.uniform(6,12))*0.025
    T.append(t.reshape(-1).astype(np.float32))
h=T[10]
for lv in (16,24,32,64):
    r=m._block_uniform_quant(h,lv); s=m._block_uniform_outlier_split(h,lv)
    print("heavy lv",lv,"plain mse %.3e bytes %d | split mse %.3e bytes %d"%(r["mse"],r["split_bytes"],s["mse"],s["split_bytes"]))
# routing: per-layer relative MSE (mse/var) fixed q5 vs adaptive
for name,f in (("fixed_q5",lambda t:m._block_uniform_quant(t,32)),("adaptive",lambda t:(m._block_uniform_outlier_split(t,64) if m._excess_kurtosis(t)>=2 else m._block_uniform_quant(t,16))),("fixed_q5_split_heavy",lambda t:(m._block_uniform_outlier_split(t,32) if m._excess_kurtosis(t)>=2 else m._block_uniform_quant(t,32)))):
    by=0; rel=[]
    for t in T:
        r=f(t); by+=r["split_bytes"]; rel.append(r["mse"]/float(np.var(t)))
    print(name,"bytes",by,"mean rel mse %.3e"%np.mean(rel), "smooth rel %.3e"%np.mean(rel[:10]))
