"""F76: sensitivity of Sn-chain RMS to the hidden active-space window (-45,55) MeV and gap definition."""
import sys, math, types, re
sys.path.insert(0,'/home/user/vmf/verification'); sys.dont_write_bytecode=True
src=open('/home/user/vmf/verification/nvg_frontier76_hfb_sn_chain_gmb_and_3p2_cas_a_audit.py').read()
import nvg_frontier76_hfb_sn_chain_gmb_and_3p2_cas_a_audit as f
G,a=f.f72._fit_separable_to_nn(-18.9,2.75)
fn_src=src[src.index("def _solve_sn_isotope_bcs"):src.index("def _part_a_sn_chain")]
for lo,hi in [(-45,55),(-40,40),(-50,70),(-45,30),(-60,100)]:
    s2=fn_src.replace('-45.0 < lv["eps"] < 55.0',f'{lo}.0 < lv["eps"] < {hi}.0').replace('lv["eps"] <= -45.0',f'lv["eps"] <= {lo}.0')
    ns=dict(f.__dict__); exec(s2,ns)
    e1=[];e2=[]
    for A,g in f.AME2020_SN_GAPS_MEV.items():
        if A==132: continue
        r=ns['_solve_sn_isotope_bcs'](A,G,a,1.0); e1.append((r["Delta_fermi_MeV"]-g)**2); e2.append((r["Delta_uv_avg_MeV"]-g)**2)
    print(f"window ({lo},{hi}): RMS fermi={math.sqrt(sum(e1)/len(e1)):.3f}  RMS uv-avg={math.sqrt(sum(e2)/len(e2)):.3f}")
