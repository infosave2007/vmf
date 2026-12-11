"""Analytic check of F63 toy ageing law (no author code): plating onset N* where eta<0 at fixed C, SEI-only EOL."""
for chem,k_sei,r0,rg,eta0 in (("LFP",0.0022,0.030,0.00028,115.0),("Na_ion",0.0025,0.036,0.00032,125.0)):
    print(chem,"SEI-only EOL cycles (0.2/k_sei)^2 =",round((0.2/k_sei)**2))
    for C in (1.5,1.2,1.0,0.75):
        x=(eta0/(62*C)-1)  # need r_int/r0 = 1+ (rg/r0)sqrt(N) > eta0/(62C) (ignoring plating feedback)
        N=(x/(rg/r0))**2 if x>0 else 0
        print(f"  C={C}: plating onset N*={N:.0f}")
