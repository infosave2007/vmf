"""Model specifications for NVG-Bench (two-condensate NVG models and Chen-Piekarewicz RMFs)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIF_DIR = REPO_ROOT / "verification"


@dataclass(frozen=True)
class CovariantModelSpec:
    """Unified specification for either a two-condensate NVG model or a standard RMF set."""

    name: str
    family: str  # "nvg_two_condensate" or "cp_rmf"
    k_bulk: int
    k_fin_nuc: int
    citation: str
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "k_bulk": self.k_bulk,
            "k_fin_nuc": self.k_fin_nuc,
            "citation": self.citation,
            "params": dict(self.params),
        }


def list_builtin_models() -> tuple[str, ...]:
    return ("NVG-Bridge8", "NL3", "FSUGold", "IU-FSU", "FSUGold2", "FSUGarnet")


def get_builtin_model(name: str) -> CovariantModelSpec:
    import sys

    if str(VERIF_DIR) not in sys.path:
        sys.path.insert(0, str(VERIF_DIR))
    import nvg_unified_nuclear_benchmarks_bridge as b9b

    if name == "NVG-Bridge8":
        b8_raw = json.loads((VERIF_DIR / "nvg_unified_primary_gate_pairing_results.json").read_text(encoding="utf-8"))
        win = b8_raw["stage_a_widened_primary_gate"]["winner"]
        return CovariantModelSpec(
            name="NVG-Bridge8",
            family="nvg_two_condensate",
            k_bulk=6,
            k_fin_nuc=0,
            citation="Kirichenko (2026) Two-Condensate Stueckelberg-Dilaton EFT (Bridge 8)",
            params={
                "n0_fm3": float(win["n0_fm3"]),
                "M_eff_over_M_N": float(win["M_eff_over_M_N"]),
                "L_MeV": float(win["L_MeV"]),
                "zeta_RMF": float(win["zeta_RMF"]),
            },
        )
    if name in b9b.RMF_COMPARATORS:
        par: Mapping[str, Any] = b9b.RMF_COMPARATORS[name]
        return CovariantModelSpec(
            name=name,
            family="cp_rmf",
            k_bulk=int(par["k_bulk"]),
            k_fin_nuc=int(par["k_fin_nuc"]),
            citation=str(par["citation"]),
            params={k: float(v) for k, v in par.items() if k not in ("citation", "k_bulk", "k_fin_nuc")},
        )
    raise ValueError(f"Unknown built-in model {name!r}; available: {list_builtin_models()}")
