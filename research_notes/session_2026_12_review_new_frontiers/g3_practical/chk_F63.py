"""Reviewer check F63: does a fixed C-rate derating (no EIS, no Lin-KK) give the same cycle life? Equal over-provisioning LCOS."""
import sys, types
sys.path.insert(0, "verification")
src = open("verification/nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit.py").read()
src = src.replace("c_rate_nom = 1.5", "c_rate_nom = CRATE")
mod = types.ModuleType("f63m"); mod.__dict__["__file__"]="verification/nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit.py"
exec(compile(src, "f63m", "exec"), mod.__dict__)
for chem in ("LFP","Na_ion"):
    for cr in (1.5, 1.2, 1.0, 0.9):
        mod.CRATE = cr
        r = mod._simulate_cell_cycling(chem, "Standard_CCCV")
        print(f"{chem:6s} fixed {cr:.1f}C no-EIS: cycles_to_80={r['cycles_to_80pct_SOH']:5d} reached={r['reached_80pct_SOH']} plating={r['plating_loss_frac']:.4f} charge_h={r['mean_charge_time_h']:.3f}")
    mod.CRATE = 1.5
    r = mod._simulate_cell_cycling(chem, "Adaptive_LinKK_Hayward")
    print(f"{chem:6s} LinKK adaptive:      cycles_to_80={r['cycles_to_80pct_SOH']:5d} reached={r['reached_80pct_SOH']} charge_h={r['mean_charge_time_h']:.3f}")
import nvg_frontier63_smart_bms_linkk_grid_storage_lcos_audit as f
print("LCOS LFP 8000 cyc, overprov 0.25 vs 0.10:", f._compute_lcos(130.0,8000,rte=0.89,overprov_frac=0.25)["LCOS_USD_MWh"], f._compute_lcos(130.0,8000,rte=0.89,overprov_frac=0.10)["LCOS_USD_MWh"])
print("LCOS LFP standard at realistic 6000 cycles (overprov 0.25):", f._compute_lcos(130.0,6000,rte=0.89,overprov_frac=0.25))
