"""Robustness of c2: follow the modes to H=m/1000 and a denser k grid; ratio rho_rad/rho_chi of the simplified background."""
import c2_preheating as c
from common import *
def bg(end):
    r0 = 3*30.**2
    def f(e, y):
        a, x, p = y; rho = r0/a**4+p*p/a**2/2+x*x/2; return [a*a*math.sqrt(rho/3), p, -2*a*math.sqrt(rho/3)*p-a*a*x]
    q = lambda e, y: math.sqrt((r0/y[0]**4+y[2]**2/y[0]**2/2+y[1]**2/2)/3)-end
    q.terminal = True
    return solve_ivp(f, (0, 400), [1., .5, 0.], method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True, events=q)
if __name__ == "__main__":
    b = bg(1/200); a, x, p = b.y[:, -1]; out = {"rho_rad_over_rho_chi_at_H=m/200": (3*900/a**4)/(p*p/a**2/2+x*x/2)}
    c.background = lambda r: bg(1/1000)
    for s in (15., 20., 25.):
        out[str(s)] = c.growth(s); print(s, out[str(s)], flush=True)
    print(out); save("c2b_late_test.json", out)
