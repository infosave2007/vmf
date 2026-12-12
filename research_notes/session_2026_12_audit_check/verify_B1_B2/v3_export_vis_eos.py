import sys, numpy as np, time
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/user/vmf/verification")
import nvg_frontier51_dark_core_halo_hess_j1731_gw170817_audit as f51
t=time.time()
eos = f51._build_frozen_f43_visible_eos()
P = np.concatenate([np.geomspace(1e-9, eos.P_m, 300, endpoint=False), np.geomspace(eos.P_m, eos.p_max, 900)])
rows = [(p, *eos.eps_dedp(float(p)), eos.n_of_P(float(p))) for p in P]
np.savetxt("v3_vis_eos.txt", np.array(rows, dtype=float), header="P eps dedp nb  P_m=%r p_max=%r" % (eos.P_m, eos.p_max))
print(eos.P_m, eos.p_max, time.time()-t)
