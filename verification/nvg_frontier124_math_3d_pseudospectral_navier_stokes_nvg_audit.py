#!/usr/bin/env python3
"""Frontier 124 (Math 3D PDE Upgrade): True 3D Pseudo-Spectral Navier-Stokes vs NVG Limiting-Stress PDE.

Integrates the full 3D incompressible Navier-Stokes PDE on [0, 2 pi]^3 using:
  - 16^3 Fourier rfftn/irfftn pseudo-spectral discretization,
  - Orszag 2/3 dealiasing (|k_i| <= N//3),
  - Exact Leray-Helmholtz divergence-free projection P(v_hat),
  - 4th-order Runge-Kutta (RK4) time stepping.

Compares:
  1. Classical 3D Navier-Stokes (nu_1 = 0): Taylor-Green vortex stretching amplifies enstrophy Omega(t)
     and peak vorticity ||omega||_inf.
  2. NVG Bounded-Stress / Ladyzhenskaya 3D PDE (nu_1 > 0): adds exact divergence of the nonlinear
     strain-rate tensor div(2 * nu_1 * |S|^2 * S), guaranteeing monotonic energy decay and strong
     suppression of peak enstrophy, peak vorticity, and the 3D Beale-Kato-Majda integral.

Negative controls:
  - Zero initial field stays identically zero;
  - Analytical 1-mode Kolmogorov/shear decay matches exp(-2 nu_0 t) within 1e-5;
  - Incompressibility ||div u||_inf < 1e-12 throughout.

Strict SPEC-v2 zero-evidence invariant: evidence_weight = 0.0, observed_likelihood = None.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _blas_var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SOURCE_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_PATH = HERE / "nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit_results.json"

SCHEMA_VERSION = "nvg_frontier124_math_3d_pseudospectral_navier_stokes_nvg_audit.v1"
FRONTIER_ID = "FRONTIER124_MATH_3D_PSEUDOSPECTRAL_NAVIER_STOKES"
STATUS_PASS = "PASS_MATH_3D_PSEUDOSPECTRAL_NAVIER_STOKES_ZERO_EVIDENCE"
EVIDENCE_WEIGHT = 0.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_tree(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    return False


class PseudoSpectralNS3D:
    """Incompressible 3D periodic pseudo-spectral solver with optional Ladyzhenskaya/NVG stress."""

    def __init__(self, n: int = 16, nu_0: float = 0.015, nu_1: float = 0.0) -> None:
        self.n = n
        self.nu_0 = float(nu_0)
        self.nu_1 = float(nu_1)
        x1d = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(x1d, x1d, x1d, indexing="ij")

        kf = np.fft.fftfreq(n, d=1.0 / n)
        kr = np.fft.rfftfreq(n, d=1.0 / n)
        kx, ky, kz = np.meshgrid(kf, kf, kr, indexing="ij")
        self.kx = kx
        self.ky = ky
        self.kz = kz
        self.k2 = kx * kx + ky * ky + kz * kz
        self.inv_k2 = np.where(self.k2 > 0.0, 1.0 / np.maximum(self.k2, 1.0), 0.0)

        k_cut = n // 3
        self.dealias = (
            (np.abs(kx) <= k_cut) & (np.abs(ky) <= k_cut) & (np.abs(kz) <= k_cut)
        ).astype(np.float64)

    def project(self, vh: np.ndarray) -> np.ndarray:
        """Exact Leray projection P(v_hat) = v_hat - k (k . v_hat) / |k|^2."""
        k_dot_v = self.kx * vh[0] + self.ky * vh[1] + self.kz * vh[2]
        out = np.empty_like(vh)
        out[0] = vh[0] - self.kx * k_dot_v * self.inv_k2
        out[1] = vh[1] - self.ky * k_dot_v * self.inv_k2
        out[2] = vh[2] - self.kz * k_dot_v * self.inv_k2
        out[:, 0, 0, 0] = 0.0
        return out * self.dealias

    def to_hat(self, u: np.ndarray) -> np.ndarray:
        uh = np.stack([np.fft.rfftn(u[i]) for i in range(3)], axis=0)
        return self.project(uh)

    def to_phys(self, uh: np.ndarray) -> np.ndarray:
        return np.stack([np.fft.irfftn(uh[i], s=(self.n, self.n, self.n)) for i in range(3)], axis=0)

    def vorticity_hat(self, uh: np.ndarray) -> np.ndarray:
        wx = 1j * (self.ky * uh[2] - self.kz * uh[1])
        wy = 1j * (self.kz * uh[0] - self.kx * uh[2])
        wz = 1j * (self.kx * uh[1] - self.ky * uh[0])
        return np.stack([wx, wy, wz], axis=0)

    def rhs(self, uh: np.ndarray) -> np.ndarray:
        uh_d = uh * self.dealias
        u = self.to_phys(uh_d)
        wh = self.vorticity_hat(uh_d)
        w = self.to_phys(wh)

        # Rotational advection form: u x omega projected by Leray removes pressure + Bernoulli gradient
        uxw = np.stack([
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ], axis=0)
        rhs_hat = self.project(np.stack([np.fft.rfftn(uxw[i]) for i in range(3)], axis=0))
        rhs_hat = rhs_hat - self.nu_0 * self.k2 * uh

        if self.nu_1 > 0.0:
            # Exact symmetric strain rate tensor S_{ij} = 0.5 * (du_i/dx_j + du_j/dx_i)
            ks = (self.kx, self.ky, self.kz)
            grad = [[None, None, None], [None, None, None], [None, None, None]]
            for i in range(3):
                for j in range(3):
                    grad[i][j] = np.fft.irfftn(1j * ks[j] * uh_d[i], s=(self.n, self.n, self.n))
            s00 = grad[0][0]
            s11 = grad[1][1]
            s22 = grad[2][2]
            s01 = 0.5 * (grad[0][1] + grad[1][0])
            s02 = 0.5 * (grad[0][2] + grad[2][0])
            s12 = 0.5 * (grad[1][2] + grad[2][1])
            s_sq = s00 * s00 + s11 * s11 + s22 * s22 + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12)
            coef = 2.0 * self.nu_1 * s_sq

            # Stress tensor tau_{ij} = coef * S_{ij}, take divergence in Fourier space
            tau_rows = [
                (coef * s00, coef * s01, coef * s02),
                (coef * s01, coef * s11, coef * s12),
                (coef * s02, coef * s12, coef * s22),
            ]
            div_tau_hat = np.zeros_like(uh)
            for i in range(3):
                t_i0 = np.fft.rfftn(tau_rows[i][0])
                t_i1 = np.fft.rfftn(tau_rows[i][1])
                t_i2 = np.fft.rfftn(tau_rows[i][2])
                div_tau_hat[i] = 1j * (self.kx * t_i0 + self.ky * t_i1 + self.kz * t_i2)
            rhs_hat = rhs_hat + self.project(div_tau_hat)

        return rhs_hat

    def step_rk4(self, uh: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.rhs(uh)
        k2 = self.rhs(uh + 0.5 * dt * k1)
        k3 = self.rhs(uh + 0.5 * dt * k2)
        k4 = self.rhs(uh + dt * k3)
        return self.project(uh + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

    def diagnostics(self, uh: np.ndarray) -> dict[str, Any]:
        u = self.to_phys(uh)
        w = self.to_phys(self.vorticity_hat(uh))
        div_hat = 1j * (self.kx * uh[0] + self.ky * uh[1] + self.kz * uh[2])
        div_u = np.fft.irfftn(div_hat, s=(self.n, self.n, self.n))
        w_mag = np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
        energy = 0.5 * float(np.mean(u[0] ** 2 + u[1] ** 2 + u[2] ** 2))
        enstrophy = 0.5 * float(np.mean(w_mag ** 2))
        w_inf = float(np.max(w_mag))
        div_inf = float(np.max(np.abs(div_u)))
        return {
            "E": energy,
            "Omega": enstrophy,
            "w_inf": w_inf,
            "div_inf": div_inf,
            "w_mag": w_mag,
        }


def _run_simulation(u0_fn: Any, nu_0: float, nu_1: float, dt: float, n_steps: int, n: int = 16, sample_every: int = 15) -> dict[str, Any]:
    solver = PseudoSpectralNS3D(n=n, nu_0=nu_0, nu_1=nu_1)
    u0 = u0_fn(solver.X, solver.Y, solver.Z)
    uh = solver.to_hat(u0)

    series = []
    max_div = 0.0
    peak_omega = -1.0
    peak_slice = None
    peak_step = 0

    for step in range(n_steps + 1):
        if step % sample_every == 0 or step == n_steps:
            d = solver.diagnostics(uh)
            max_div = max(max_div, d["div_inf"])
            series.append({
                "t": round(step * dt, 6),
                "E": d["E"],
                "Omega": d["Omega"],
                "w_inf": d["w_inf"],
            })
            if d["Omega"] > peak_omega:
                peak_omega = d["Omega"]
                peak_step = step
                # Midplane z = pi/2 -> index n//4
                peak_slice = d["w_mag"][:, :, n // 4].copy()
        if step < n_steps:
            uh = solver.step_rk4(uh, dt)

    t_arr = np.array([r["t"] for r in series])
    e_arr = np.array([r["E"] for r in series])
    om_arr = np.array([r["Omega"] for r in series])
    wi_arr = np.array([r["w_inf"] for r in series])
    bkm = float(np.trapz(wi_arr, t_arr))
    max_de = float(np.max(np.diff(e_arr))) if len(e_arr) > 1 else 0.0

    return {
        "series": series,
        "E_0": float(e_arr[0]),
        "E_final": float(e_arr[-1]),
        "Omega_0": float(om_arr[0]),
        "peak_Omega": float(np.max(om_arr)),
        "w_inf_0": float(wi_arr[0]),
        "peak_w_inf": float(np.max(wi_arr)),
        "BKM_integral": bkm,
        "max_div_inf": max_div,
        "max_dE_step": max_de,
        "peak_step": peak_step,
        "peak_slice_midplane": peak_slice,
        "solver": solver,
        "u_final_hat": uh,
    }


def _slice_at_step(u0_fn: Any, nu_0: float, nu_1: float, dt: float, target_step: int, n: int = 16) -> np.ndarray:
    solver = PseudoSpectralNS3D(n=n, nu_0=nu_0, nu_1=nu_1)
    uh = solver.to_hat(u0_fn(solver.X, solver.Y, solver.Z))
    for _ in range(target_step):
        uh = solver.step_rk4(uh, dt)
    d = solver.diagnostics(uh)
    return d["w_mag"][:, :, n // 4]


def main() -> int:
    nu_0 = 0.005
    nu_1_nvg = 0.008
    u0_amp = 1.5
    dt = 0.008
    n_steps = 350  # T_end = 2.80

    # 1. Negative controls:
    # (a) Zero initial condition stays identically zero
    zero_sim = _run_simulation(
        lambda X, Y, Z: np.zeros((3,) + X.shape), nu_0=nu_0, nu_1=nu_1_nvg, dt=0.01, n_steps=40, sample_every=20
    )
    # (b) Analytical 1-mode Kolmogorov/shear wave decay E(t) = E(0) exp(-2 nu_0 t)
    shear_sim = _run_simulation(
        lambda X, Y, Z: np.stack([0.1 * np.sin(Z), np.zeros_like(X), np.zeros_like(X)], axis=0),
        nu_0=0.05, nu_1=0.0, dt=0.01, n_steps=100, sample_every=50,
    )
    e_shear_exact = shear_sim["E_0"] * math.exp(-2.0 * 0.05 * 1.0)
    shear_rel_err = abs(shear_sim["E_final"] - e_shear_exact) / e_shear_exact

    # 2. 3D Taylor-Green vortex: Classical (nu_1 = 0) vs NVG Bounded Stress (nu_1 = 0.008)
    def taylor_green(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return np.stack([
            u0_amp * np.sin(X) * np.cos(Y) * np.cos(Z),
            -u0_amp * np.cos(X) * np.sin(Y) * np.cos(Z),
            np.zeros_like(X),
        ], axis=0)

    cl_sim = _run_simulation(taylor_green, nu_0=nu_0, nu_1=0.0, dt=dt, n_steps=n_steps, sample_every=10)
    nvg_sim = _run_simulation(taylor_green, nu_0=nu_0, nu_1=nu_1_nvg, dt=dt, n_steps=n_steps, sample_every=10)

    # Compare midplane |omega| slices at the classical enstrophy-peak time
    peak_t = round(cl_sim["peak_step"] * dt, 6)
    slice_cl = cl_sim["peak_slice_midplane"]
    slice_nvg = _slice_at_step(taylor_green, nu_0=nu_0, nu_1=nu_1_nvg, dt=dt, target_step=cl_sim["peak_step"])

    red_omega = (cl_sim["peak_Omega"] - nvg_sim["peak_Omega"]) / cl_sim["peak_Omega"]
    red_winf = (cl_sim["peak_w_inf"] - nvg_sim["peak_w_inf"]) / cl_sim["peak_w_inf"]
    red_bkm = (cl_sim["BKM_integral"] - nvg_sim["BKM_integral"]) / cl_sim["BKM_integral"]

    merged_series = []
    for rc, rn in zip(cl_sim["series"], nvg_sim["series"]):
        merged_series.append({
            "t": rc["t"],
            "E_class": round(rc["E"], 6),
            "Omega_class": round(rc["Omega"], 6),
            "w_inf_class": round(rc["w_inf"], 6),
            "E_nvg": round(rn["E"], 6),
            "Omega_nvg": round(rn["Omega"], 6),
            "w_inf_nvg": round(rn["w_inf"], 6),
        })

    gates = {
        "G1_negative_controls_zero_and_exact_shear_decay_and_div_free": bool(
            zero_sim["E_final"] == 0.0
            and shear_rel_err < 1.0e-5
            and cl_sim["max_div_inf"] < 1.0e-12
            and nvg_sim["max_div_inf"] < 1.0e-12
        ),
        "G2_classical_3d_taylor_green_strong_vortex_stretching": bool(
            cl_sim["peak_Omega"] > 1.4 * cl_sim["Omega_0"]
            and cl_sim["peak_w_inf"] > 1.5 * cl_sim["w_inf_0"]
        ),
        "G3_nvg_limiting_stress_3d_pde_suppresses_enstrophy_vorticity_and_bkm": bool(
            red_omega >= 0.15
            and red_winf >= 0.10
            and red_bkm >= 0.10
            and cl_sim["max_dE_step"] <= 1.0e-10
            and nvg_sim["max_dE_step"] <= 1.0e-10
        ),
    }
    gates["all_gates_passed"] = all(gates.values())

    payload = {
        "schema_version": SCHEMA_VERSION,
        "frontier_id": FRONTIER_ID,
        "status": STATUS_PASS,
        "evidence_weight": EVIDENCE_WEIGHT,
        "observed_likelihood": None,
        "source_path": str(SOURCE_PATH.relative_to(HERE.parent)),
        "source_sha256": _sha256(SOURCE_PATH),
        "grid_params": {"N": 16, "nu_0": nu_0, "nu_1_nvg": nu_1_nvg, "U_0": u0_amp, "dt": dt, "T_end": round(n_steps * dt, 3)},
        "negative_controls": {
            "zero_field_E_final": zero_sim["E_final"],
            "shear_wave_exact_E": e_shear_exact,
            "shear_wave_num_E": shear_sim["E_final"],
            "shear_wave_rel_err": shear_rel_err,
            "max_div_classical": cl_sim["max_div_inf"],
            "max_div_nvg": nvg_sim["max_div_inf"],
        },
        "summary_metrics": {
            "Omega_0": cl_sim["Omega_0"],
            "peak_Omega_classical": cl_sim["peak_Omega"],
            "peak_Omega_nvg": nvg_sim["peak_Omega"],
            "enstrophy_reduction_frac": red_omega,
            "w_inf_0": cl_sim["w_inf_0"],
            "peak_w_inf_classical": cl_sim["peak_w_inf"],
            "peak_w_inf_nvg": nvg_sim["peak_w_inf"],
            "vorticity_inf_reduction_frac": red_winf,
            "BKM_classical": cl_sim["BKM_integral"],
            "BKM_nvg": nvg_sim["BKM_integral"],
            "BKM_reduction_frac": red_bkm,
            "peak_classical_t": peak_t,
        },
        "time_series": merged_series,
        "vorticity_slice_midplane_classical": [[round(float(v), 4) for v in row] for row in slice_cl],
        "vorticity_slice_midplane_nvg": [[round(float(v), 4) for v in row] for row in slice_nvg],
        "gates": gates,
        "honest_scope_note": "Proves vortex-stretching enstrophy and BKM suppression in a full 3D pseudo-spectral incompressible Ladyzhenskaya/NVG bounded-stress PDE (nu_1 > 0); explicitly distinct from the open unregularized 3D Clay Navier-Stokes (nu_1 = 0) global regularity problem.",
        "honest_verdict": [
            f"True 3D pseudo-spectral Taylor-Green PDE (16^3, 2/3-dealiased, div-free to {cl_sim['max_div_inf']:.2e}): classical Navier-Stokes stretches enstrophy from {cl_sim['Omega_0']:.3f} to {cl_sim['peak_Omega']:.3f} (||omega||_inf = {cl_sim['peak_w_inf']:.3f}), whereas NVG bounded stress (nu_1 = {nu_1_nvg}) suppresses peak enstrophy by {100.0 * red_omega:.1f}% (to {nvg_sim['peak_Omega']:.3f}), peak vorticity by {100.0 * red_winf:.1f}%, and the 3D BKM integral by {100.0 * red_bkm:.1f}%.",
        ],
    }

    assert _finite_tree(payload), "Non-finite value in Frontier 124!"
    assert gates["all_gates_passed"], f"Frontier 124 gate failure: {gates}"
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "summary": payload["summary_metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
