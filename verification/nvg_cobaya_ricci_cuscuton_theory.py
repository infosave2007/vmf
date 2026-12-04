#!/usr/bin/env python3
"""Production Cobaya Theory & DESI DR2 Likelihood for NVG Frontier 27D.

Provides:
1. ``NVGRicciCuscutonCAMB`` (subclassing ``cobaya.theories.camb.CAMB`` plus
   ``NVGRicciTransfers``) so Cobaya natively solves the dynamical Ricci-curvature
   trigger ODE:
       V_eff(phi, R) = V0 (1 - exp(-phi^2 / f^2))^3 + 0.5 * xi_ricci * R * phi^2
   and attaches the resulting ``DarkEnergyFluid(cs2=cs2_early)`` + ``set_w_a_table``
   directly to CAMB's ``CAMBparams`` before transfer/Cl evaluation while
   preserving Cobaya's fast/slow speed hierarchy.
2. ``NVGDesiDR2Likelihood`` exposing the official correlated DESI DR2 (13x13,
   arXiv:2503.14738) BAO likelihood bundled in ``planck2018_plik_lite_lensing_desi_dr2.npz``.
3. ``NVGRicciCuscutonTheory`` (legacy standalone helper kept for compatibility).

Strictly SPEC-v2 zero-evidence (evidence_weight = 0.0).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from camb import dark_energy
import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nvg_frontier27c_plik_lite_lensing_desi_dr2_mcmc_audit import (  # noqa: E402
    C_KM_S,
    DATA_BUNDLE_PATH as PLANCK_DESI_BUNDLE,
)
from nvg_frontier27d_act_dr6_pantheon_ricci_trigger_audit import (  # noqa: E402
    build_camb_params_27d,
    solve_ricci_trigger_ode,
)

try:
    from cobaya.likelihood import Likelihood as _CobayaLikelihood  # type: ignore[import-not-found]
    from cobaya.theories.camb.camb import (  # type: ignore[import-not-found]
        CAMB as _CobayaCAMB,
        CambTransfers as _CobayaCambTransfers,
    )
    from cobaya.theory import Theory as _CobayaTheory  # type: ignore[import-not-found]

    HAS_COBAYA = True
except ImportError:  # pragma: no cover - optional runtime dependency for overnight MCMC
    HAS_COBAYA = False

    class _CobayaTheory:  # type: ignore[no-redef]
        def initialize(self) -> None:
            pass

    class _CobayaCAMB:  # type: ignore[no-redef]
        stop_at_error: bool = False
        _transfer_requires: set[str] = set()

        def initialize(self) -> None:
            pass

        def get_can_provide_params(self) -> set[str]:
            return set()

        def _get_derived(self, p: str, intermediates: Any) -> Any:
            return None

    class _CobayaCambTransfers:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.requires: set[str] = set()

        def get_can_support_params(self) -> set[str]:
            return set()

    class _CobayaLikelihood:  # type: ignore[no-redef]
        def initialize(self) -> None:
            pass


class NVGRicciTransfers(_CobayaCambTransfers):
    """CambTransfers helper accepting NVG Ricci-trigger parameters."""

    def get_can_support_params(self) -> set[str]:
        supported = set(super().get_can_support_params())
        return supported | {"nvg_v0_fac", "cs2_early"}


class NVGRicciCuscutonCAMB(_CobayaCAMB):
    """True Cobaya CAMB subclass injecting Ricci-triggered DarkEnergyFluid."""

    xi_ricci: float = 0.70
    default_cs2_early: float = 0.85

    def initialize(self) -> None:
        super().initialize()
        self.xi_ricci = float(getattr(self, "xi_ricci", 0.70))
        self.default_cs2_early = float(getattr(self, "default_cs2_early", 0.85))
        self._ricci_meta_cache: dict[tuple[float, float, float, float, float], dict[str, float]] = {}

    def get_helper_theories(self) -> dict[str, Any]:
        self._camb_transfers = NVGRicciTransfers(
            self,
            "camb.transfers",
            {"stop_at_error": self.stop_at_error},
            timing=getattr(self, "timer", None),
        )
        self._camb_transfers.requires = self._transfer_requires
        return {"camb.transfers": self._camb_transfers}

    def get_can_provide_params(self) -> set[str]:
        return set(super().get_can_provide_params()) | {
            "z_peak_ricci",
            "f_peak_ricci",
            "z_eq_ricci",
        }

    def set(self, params_values_dict: dict[str, Any], state: dict[str, Any]) -> Any:
        clean_params = dict(params_values_dict)
        v0_fac = float(clean_params.pop("nvg_v0_fac", 0.293))
        cs2_val = float(clean_params.pop("cs2_early", self.default_cs2_early))

        params = super().set(clean_params, state)
        if not params:
            return False

        H0 = float(params.H0)
        ombh2 = float(params.ombh2)
        omch2 = float(params.omch2)
        if not (0.01 < v0_fac < 2.0 and 0.1 < cs2_val <= 1.0):
            return False

        ode_res = solve_ricci_trigger_ode(
            H0, ombh2, omch2, xi=self.xi_ricci, v0_fac=v0_fac
        )
        de = dark_energy.DarkEnergyFluid(cs2=cs2_val)
        de.set_w_a_table(ode_res["a_tab"], ode_res["w_tab"])
        params.DarkEnergy = de

        meta = {
            "z_peak_ricci": float(ode_res["z_peak"]),
            "f_peak_ricci": float(ode_res["f_peak"]),
            "z_eq_ricci": float(ode_res["z_eq"]),
        }
        key = (round(H0, 12), round(ombh2, 12), round(omch2, 12), round(v0_fac, 12), round(cs2_val, 12))
        if len(self._ricci_meta_cache) > 64:
            self._ricci_meta_cache.clear()
        self._ricci_meta_cache[key] = meta
        try:
            params._nvg_ricci_meta = meta
        except Exception:
            pass
        return params

    def _get_derived(self, p: str, intermediates: Any) -> Any:
        cp = getattr(intermediates, "camb_params", None)
        meta = getattr(cp, "_nvg_ricci_meta", None) if cp is not None else None
        if isinstance(meta, dict) and p in meta:
            return meta[p]
        return super()._get_derived(p, intermediates)


class NVGDesiDR2Likelihood(_CobayaLikelihood):
    """Correlated 13x13 DESI DR2 (arXiv:2503.14738) BAO likelihood for Cobaya."""

    type: str = "BAO"
    bundle_path: str = str(PLANCK_DESI_BUNDLE)
    speed: float = 2000.0

    def initialize(self) -> None:
        path = Path(getattr(self, "bundle_path", str(PLANCK_DESI_BUNDLE)))
        if not path.is_file():
            path = PLANCK_DESI_BUNDLE
        z = np.load(path, allow_pickle=False)
        self.z_arr = z["desi_z"].astype(float)
        self.mean = z["desi_val"].astype(float)
        self.qty = [str(q) for q in z["desi_qty"]]
        self.inv_cov = np.linalg.inv(z["desi_cov"].astype(float))
        self.unique_z = np.unique(self.z_arr)

    def get_requirements(self) -> dict[str, Any]:
        return {
            "angular_diameter_distance": {"z": self.unique_z},
            "Hubble": {"z": self.unique_z, "units": "km/s/Mpc"},
            "rdrag": None,
        }

    def logp(self, **params_values: Any) -> float:
        r_d = float(self.provider.get_param("rdrag"))
        da = np.asarray(self.provider.get_angular_diameter_distance(self.unique_z), dtype=float)
        hz = np.asarray(self.provider.get_Hubble(self.unique_z, units="km/s/Mpc"), dtype=float)
        z_map = {float(zv): i for i, zv in enumerate(self.unique_z)}

        pred = np.zeros_like(self.mean)
        for i, (zv, qty) in enumerate(zip(self.z_arr, self.qty)):
            j = z_map[float(zv)]
            dm = (1.0 + float(zv)) * da[j]
            dh = C_KM_S / hz[j]
            if qty == "DM_over_rs":
                pred[i] = dm / r_d
            elif qty == "DH_over_rs":
                pred[i] = dh / r_d
            elif qty == "DV_over_rs":
                pred[i] = ((float(zv) * (dm ** 2) * dh) ** (1.0 / 3.0)) / r_d
            else:
                raise ValueError(f"Unsupported DESI DR2 observable: {qty}")

        diff = pred - self.mean
        chi2 = float(diff @ self.inv_cov @ diff)
        if not math.isfinite(chi2):
            return -np.inf
        return -0.5 * chi2


class NVGRicciCuscutonTheory(_CobayaTheory):
    """Standalone helper computing Ricci-triggered w_eff(a) + derived peak stats."""

    xi_ricci: float = 0.70
    cs2_early: float = 0.85

    def initialize(self) -> None:
        self.xi_ricci = float(getattr(self, "xi_ricci", 0.70))
        self.cs2_early = float(getattr(self, "cs2_early", 0.85))

    def get_can_provide(self) -> list[str]:
        return ["nvg_w_a_table", "dark_energy_fluid_params"]

    def get_can_provide_params(self) -> list[str]:
        return ["z_peak_ricci", "f_peak_ricci", "z_eq_ricci"]

    def get_allow_agnostic(self) -> bool:
        return True

    def compute_fluid_table(
        self,
        H0: float,
        ombh2: float,
        omch2: float,
        nvg_v0_fac: float,
        cs2_early: float | None = None,
        xi_ricci: float | None = None,
    ) -> dict[str, Any]:
        xi_val = self.xi_ricci if xi_ricci is None else float(xi_ricci)
        cs2_val = self.cs2_early if cs2_early is None else float(cs2_early)
        ode_res = solve_ricci_trigger_ode(H0, ombh2, omch2, xi=xi_val, v0_fac=nvg_v0_fac)
        de = dark_energy.DarkEnergyFluid(cs2=cs2_val)
        de.set_w_a_table(ode_res["a_tab"], ode_res["w_tab"])
        return {
            "dark_energy_object": de,
            "a_tab": ode_res["a_tab"],
            "w_tab": ode_res["w_tab"],
            "z_peak_ricci": ode_res["z_peak"],
            "f_peak_ricci": ode_res["f_peak"],
            "z_eq_ricci": ode_res["z_eq"],
        }

    def calculate(self, state: dict[str, Any], want_derived: bool = True, **params_values: Any) -> bool:
        H0 = float(params_values["H0"])
        ombh2 = float(params_values["ombh2"])
        omch2 = float(params_values["omch2"])
        v0_fac = float(params_values.get("nvg_v0_fac", 0.29))
        cs2_val = float(params_values.get("cs2_early", self.cs2_early))
        xi_val = float(params_values.get("xi_ricci", self.xi_ricci))
        out = self.compute_fluid_table(H0, ombh2, omch2, v0_fac, cs2_val, xi_val)
        state["nvg_w_a_table"] = (out["a_tab"], out["w_tab"], cs2_val)
        state["dark_energy_fluid_params"] = out["dark_energy_object"]
        if want_derived:
            state["derived"] = {
                "z_peak_ricci": out["z_peak_ricci"],
                "f_peak_ricci": out["f_peak_ricci"],
                "z_eq_ricci": out["z_eq_ricci"],
            }
        return True


def run_self_test() -> dict[str, Any]:
    """Verify plugin interface & CAMB injection cleanly without requiring Cobaya."""
    import camb

    plugin = NVGRicciCuscutonTheory()
    plugin.initialize()
    state: dict[str, Any] = {}
    ok = plugin.calculate(
        state,
        want_derived=True,
        H0=71.99,
        ombh2=0.02281,
        omch2=0.1331,
        nvg_v0_fac=0.290,
        cs2_early=0.85,
        xi_ricci=0.70,
    )
    assert ok is True
    pars, info = build_camb_params_27d(
        "nvg_ricci", 71.99, 0.02281, 0.1331, 0.9888, 2.166, 0.0601, 0.290, 0.85, lens_acc=1
    )
    bg = camb.get_background(pars)
    der = bg.get_derived_params()
    return {
        "has_cobaya_installed": HAS_COBAYA,
        "has_camb_subclass": issubclass(NVGRicciCuscutonCAMB, _CobayaCAMB),
        "z_peak_ricci": state["derived"]["z_peak_ricci"],
        "f_peak_ricci": state["derived"]["f_peak_ricci"],
        "r_d_Mpc": float(der["rdrag"]),
        "thetastar_100": float(der["thetastar"]),
        "self_test_passed": bool(
            state["derived"]["f_peak_ricci"] > 0.04
            and info["xi"] == 0.70
            and issubclass(NVGRicciCuscutonCAMB, _CobayaCAMB)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NVG Ricci-Cuscuton Cobaya theory plugin.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        assert res["self_test_passed"], res
        print(
            f"Cobaya NVG plugin self-test PASS (cobaya_installed={res['has_cobaya_installed']}): "
            f"z_peak={res['z_peak_ricci']:.1f}, f_peak={res['f_peak_ricci']:.4f}, "
            f"r_d={res['r_d_Mpc']:.2f} Mpc, 100theta*={res['thetastar_100']:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
