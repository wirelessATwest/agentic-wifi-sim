"""Simulation configuration.

Every scheme (Fixed, Random, RL, FRL and later agentic schemes) reads its
parameters from one ``SimConfig`` object, so all schemes are always compared
under the same radio, traffic and QoE settings. Units are part of every field
name (``_dbm``, ``_mhz``, ``_mbps``, ``_s``, ``_m``).

The defaults reproduce Table 1 of the NESXR 2026 FeMLA paper.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from enum import IntEnum
from pathlib import Path
from typing import Any


class FairStrategy(IntEnum):
    """How FRL turns neighbour local metrics into a global learning metric."""

    MINIMAX = 1  # GLM = min of neighbourhood QoE (max-min fairness, used in FeMLA)
    AVG_FAIR = 2  # GLM = mean of neighbourhood delay-gap loss (minimised)
    PROP_FAIR = 3  # GLM = mean of log utility (proportional fairness)


@dataclass(frozen=True)
class RadioConfig:
    """Topology, propagation and PHY abstraction."""

    tx_power_dbm: float = 20.0
    noise_power_dbm: float = -96.0
    area_x_m: float = 200.0
    area_y_m: float = 200.0
    sta_offset_y_m: float = 10.0  # STA i sits 10 m (in y) from AP i
    num_links: int = 2
    link_width_mhz: float = 40.0
    # AP-to-AP received power at or above this joins the interference /
    # collaboration neighbourhood used by FRL.
    neighbour_rssi_threshold_dbm: float = -82.0
    # TMB indoor path-loss model: PL = pl0 + 10*gamma*log10(d) + k*w*d
    pl0_db: float = 54.12
    pl_gamma: float = 2.06067
    pl_k: float = 5.25
    pl_w: float = 0.1467


@dataclass(frozen=True)
class TrafficConfig:
    """Per-AP XR and background traffic and the XR QoE definition."""

    step_duration_s: float = 0.01  # 10 ms per decision step
    xr_arrival_mbps: float = 30.0
    bg_arrival_mbps: float = 10.0
    xr_capacity_share: float = 0.7  # fraction of AP rate reserved for XR
    bg_capacity_share: float = 0.3
    xr_target_throughput_mbps: float = 25.0
    xr_target_delay_s: float = 0.020
    xr_delay_cap_s: float = 1.0
    qoe_throughput_weight: float = 0.6  # alpha
    qoe_delay_weight: float = 0.4  # beta


@dataclass(frozen=True)
class LearningConfig:
    """Settings shared by the learning schemes (RL and FRL)."""

    reward: str = "qoe"  # "qoe", "rate" or "xr_throughput"
    fair_strategy: FairStrategy = FairStrategy.MINIMAX


@dataclass(frozen=True)
class SimConfig:
    num_aps: int = 16
    num_realizations: int = 500
    num_steps: int = 1000
    seed: int = 100
    radio: RadioConfig = field(default_factory=RadioConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)

    def __post_init__(self) -> None:
        if self.num_aps < 1:
            raise ValueError("num_aps must be >= 1")
        if self.num_aps > MAX_APS_PER_LAYOUT:
            raise ValueError(f"num_aps must be <= {MAX_APS_PER_LAYOUT}")
        if self.radio.num_links < 1:
            raise ValueError("num_links must be >= 1")
        if self.learning.reward not in ("qoe", "rate", "xr_throughput"):
            raise ValueError(f"unknown reward {self.learning.reward!r}")
        t = self.traffic
        if t.xr_capacity_share < 0 or t.bg_capacity_share < 0:
            raise ValueError("capacity shares must be non-negative")
        if t.xr_capacity_share + t.bg_capacity_share > 1.0 + 1e-9:
            raise ValueError("xr_capacity_share + bg_capacity_share must be <= 1")
        if t.step_duration_s <= 0:
            raise ValueError("step_duration_s must be positive")

    # ---- helpers -------------------------------------------------------
    def with_overrides(self, **kwargs: Any) -> "SimConfig":
        """Return a copy with top-level or dotted overrides, e.g.
        ``cfg.with_overrides(num_aps=8, **{"traffic.xr_arrival_mbps": 20})``."""
        top: dict[str, Any] = {}
        nested: dict[str, dict[str, Any]] = {}
        for key, value in kwargs.items():
            if "." in key:
                section, name = key.split(".", 1)
                nested.setdefault(section, {})[name] = value
            else:
                top[key] = value
        for section, values in nested.items():
            top[section] = replace(getattr(self, section), **values)
        return replace(self, **top)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["learning"]["fair_strategy"] = int(self.learning.fair_strategy)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimConfig":
        data = dict(data)
        radio = RadioConfig(**data.pop("radio", {}))
        traffic = TrafficConfig(**data.pop("traffic", {}))
        learning_d = dict(data.pop("learning", {}))
        if "fair_strategy" in learning_d:
            learning_d["fair_strategy"] = FairStrategy(learning_d["fair_strategy"])
        learning = LearningConfig(**learning_d)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(radio=radio, traffic=traffic, learning=learning, **data)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load_json(cls, path: str | Path) -> "SimConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


# The layout generator always draws this many AP positions per realization,
# matching the NESXR code (xyCoordinates16). Smaller networks use the first N.
MAX_APS_PER_LAYOUT = 16

# Network sizes swept in the NESXR code.
NESXR26_AP_COUNTS = (2, 4, 8, 12, 16)


def nesxr26_config(**overrides: Any) -> SimConfig:
    """The configuration stated in the NESXR 2026 paper (Table 1)."""
    return SimConfig().with_overrides(**overrides) if overrides else SimConfig()


def nesxr26_frl_log_config(**overrides: Any) -> SimConfig:
    """The traffic settings the NESXR 2026 FRL logs were actually produced with.

    ``run_frl.py`` looked up ``XR_ARRIVAL_BPS``/``R_STAR_BPS``/``BG_ARRIVAL_BPS``
    which did not exist in ``config.py`` and silently fell back to 8 Mbps XR,
    a 10 Mbps throughput target and no background traffic. Kept only so those
    logs can be reproduced and compared; do not use for new experiments.
    """
    base = SimConfig().with_overrides(
        **{
            "traffic.xr_arrival_mbps": 8.0,
            "traffic.bg_arrival_mbps": 0.0,
            "traffic.xr_target_throughput_mbps": 10.0,
        }
    )
    return base.with_overrides(**overrides) if overrides else base
