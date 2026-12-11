"""T2: equatorial ISCO and efficiency in Kerr-Hayward (Bambi-Modesto rotating Hayward).

Metric (M = 1 units): Kerr in Boyer-Lindquist form with M -> m(r) = r^3 / (r^3 + 2 l2),
l2 = (ell/M)^2.  Same form as verification/nvg_frontier112_*::_metric_coeffs.

Own code: exact symbolic derivatives (sympy) evaluated in mpmath (30 digits; ISCO bisection to 1e-24 relative).
"""
from __future__ import annotations

import functools

import mpmath as mp
import sympy as sp

mp.mp.dps = 30

_r, _a, _l2 = sp.symbols("r a l2", real=True)
_m = _r**3 / (_r**3 + 2 * _l2)
_gtt = -(1 - 2 * _m / _r)
_gtp = -2 * _m * _a / _r
_gpp = _r**2 + _a**2 + 2 * _m * _a**2 / _r
_d_gtt, _d_gtp, _d_gpp = (sp.diff(g, _r) for g in (_gtt, _gtp, _gpp))
_Om = (-_d_gtp + sp.sqrt(_d_gtp**2 - _d_gtt * _d_gpp)) / _d_gpp  # prograde for a>0
_N = -(_gtt + 2 * _gtp * _Om + _gpp * _Om**2)
_E = -(_gtt + _gtp * _Om) / sp.sqrt(_N)
_dE = sp.diff(_E, _r)

f_N = sp.lambdify((_r, _a, _l2), _N, "mpmath")
f_E = sp.lambdify((_r, _a, _l2), _E, "mpmath")
f_dE = sp.lambdify((_r, _a, _l2), _dE, "mpmath")
f_Om = sp.lambdify((_r, _a, _l2), _Om, "mpmath")


def mfun(r, l2):
    return r**3 / (r**3 + 2 * l2)


def delta(r, a, l2):
    return r * r - 2 * mfun(r, l2) * r + a * a


@functools.lru_cache(maxsize=4096)
def _degenerate_point_cached(l2_str):
    return _degenerate_point(mp.mpf(l2_str))


def degenerate_point(l2):
    return _degenerate_point_cached(mp.nstr(mp.mpf(l2), 40))


def _degenerate_point(l2):
    """r* maximising F(r) = 2 r m(r) - r^2; a_max^2 = F(r*)."""
    l2 = mp.mpf(l2)
    F = lambda r: 2 * r * mfun(r, l2) - r * r
    dF = lambda r: (2 * r**6 + 16 * l2 * r**3) / (r**3 + 2 * l2) ** 2 - 2 * r  # exact F'(r)
    lo, hi = mp.mpf("0.05"), mp.mpf(2)
    # bracket the root of dF from above: dF(2) < 0; scan downward
    rs = [hi - (hi - lo) * k / 400 for k in range(401)]
    prev = rs[0]
    for x in rs[1:]:
        if dF(x) > 0 > dF(prev):
            rstar = mp.findroot(dF, (x, prev), solver="anderson")
            return rstar, mp.sqrt(F(rstar)) if F(rstar) > 0 else mp.mpf(0)
        prev = x
    raise RuntimeError("no degenerate point")


def a_max(l2):
    return degenerate_point(l2)[1]


def r_plus(a, l2):
    """Outer horizon radius (largest root of Delta)."""
    rstar, amax = degenerate_point(l2)
    if abs(a) > amax:
        return None
    if abs(a) == amax:
        return rstar
    hi = mp.mpf(3)
    return mp.findroot(lambda r: delta(r, a, l2), (rstar, hi), solver="illinois")


def isco(a, l2):
    """Return dict(r_isco, E_isco, eta) for prograde (a>0) / retrograde (a<0) equatorial orbit."""
    a = mp.mpf(a)
    l2 = mp.mpf(l2)
    rp = r_plus(a, l2)
    if rp is None:
        raise ValueError("no horizon")
    # log grid in x = r - r_plus, scanned from outside inward
    xs = [mp.mpf(10) ** (mp.mpf(k) / 10) for k in range(15, -14 * 10 - 1, -1)]
    prev_r = None
    for x in xs:
        rv = rp + x
        Nv = f_N(rv, a, l2)
        if mp.im(Nv) != 0 or mp.re(Nv) <= 0:
            bad = True
        else:
            d = f_dE(rv, a, l2)
            bad = mp.re(d) <= 0
        if bad:
            if prev_r is None:
                raise RuntimeError("grid starts inside ISCO")
            lo, hi = rv, prev_r
            # make sure lo is a genuine dE<0 point with N>0, else bisect on a combined indicator
            for _ in range(200):
                mid = (lo + hi) / 2
                Nm = f_N(mid, a, l2)
                if mp.im(Nm) != 0 or mp.re(Nm) <= 0 or mp.re(f_dE(mid, a, l2)) <= 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < mp.mpf(10) ** -24 * hi:
                    break
            r_is = hi
            E_is = mp.re(f_E(r_is, a, l2))
            return {"r_isco": r_is, "E_isco": E_is, "eta": 1 - E_is, "r_plus": rp}
        prev_r = rv
    raise RuntimeError("ISCO not found")


def kerr_bpt(a):
    a = mp.mpf(a)
    s = 1 if a >= 0 else -1
    aa = abs(a)
    z1 = 1 + mp.cbrt(1 - aa * aa) * (mp.cbrt(1 + aa) + mp.cbrt(1 - aa))
    z2 = mp.sqrt(3 * aa * aa + z1 * z1)
    r = 3 + z2 - s * mp.sqrt((3 - z1) * (3 + z1 + 2 * z2))
    E = mp.sqrt(1 - 2 / (3 * r))
    return {"r_isco": r, "E_isco": E, "eta": 1 - E}
