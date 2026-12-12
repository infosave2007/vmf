"""Verifier 6.5: seeds 50001..50300 (disjoint from checker's 1..200/1000) on repo forward+inverse functions (imported;
main() not run). Same draw order as main(): 1% noise first, then 5% from the same generator."""
import sys, json
sys.dont_write_bytecode=True; sys.path.insert(0,"/home/user/vmf/verification")
import numpy as np, warnings
import nvg_frontier122_math_inverse_spectral_echo_reconstruction_audit as f
M,A=4.80,0.88; L=f.ELL_TRUE_KM
df=f._kerr_hayward_echo_comb_hz(M,A,L); n=np.arange(1,9,dtype=float); fc=n*df
def run(seed):
    rng=np.random.default_rng(seed)
    f1=fc*(1+rng.normal(0,0.01,8)); f5=fc*(1+rng.normal(0,0.05,8))
    try:
        e1=f._inverse_reconstruct_ell(f1,M,A)["rel_error_pct"]; e5=f._inverse_reconstruct_ell(f5,M,A)["rel_error_pct"]
        return e1,e5,False
    except Exception as ex:
        return float("nan"),float("nan"),True
orig=run(20261208)
res=[run(s) for s in range(50001,50301)]
e1=np.array([r[0] for r in res]); e5=np.array([r[1] for r in res]); fail=sum(r[2] for r in res)
gate=np.nansum((e1<1.0)&(e5<3.0))
out=dict(df_true=df,orig_seed_err1=orig[0],orig_seed_err5=orig[1],n_seeds=300,solver_failures=int(fail),gate_G3_pass=int(gate),
 err1_median=float(np.nanmedian(e1)),err1_p95=float(np.nanpercentile(e1,95)),err1_max=float(np.nanmax(e1)),
 err5_median=float(np.nanmedian(e5)),err5_p95=float(np.nanpercentile(e5,95)),err5_max=float(np.nanmax(e5)),
 frac_err5_better_than_orig=float(np.mean(e5<orig[1])),frac_err1_within_5pct_of_0p0175=float(np.mean(np.abs(e1-0.0175)<0.001)))
# forward-map discontinuity scan around ell_true
ells=L*(1+np.linspace(-0.001,0.001,401)); v=np.array([f._kerr_hayward_echo_comb_hz(M,A,float(e)) for e in ells])
j=int(np.argmax(np.abs(np.diff(v)))); out["max_jump_Hz"]=float(np.diff(v)[j]); out["jump_at_rel_offset_pct"]=float((ells[j]/L-1)*100); out["typical_step_Hz"]=float(np.median(np.abs(np.diff(v))))
# sensitivity d ln ell / d ln df (smooth part), and effect of M, a mis-knowledge on clean data
e_hi=f._kerr_hayward_echo_comb_hz(M,A,L*1.01); out["dlnDf_dlnell_local"]=float((e_hi/df-1)/0.01)
out["clean_M_plus1pct_err"]=f._inverse_reconstruct_ell(fc,M*1.01,A)["rel_error_pct"]
try: out["clean_a_plus0p02_err"]=f._inverse_reconstruct_ell(fc,M,A+0.02)["rel_error_pct"]
except Exception as ex: out["clean_a_plus0p02_err"]="fail: "+str(ex)[:80]
json.dump(out,open("v65_f122_seeds.json","w"),indent=1); print(json.dumps(out,indent=1))
