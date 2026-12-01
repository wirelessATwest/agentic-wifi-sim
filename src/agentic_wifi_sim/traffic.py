"""Per-AP XR and background queues, and the XR QoE score.

Each step of duration ``dt``:

1. XR and background bits arrive at constant rates.
2. The AP's PHY rate is split into an XR share and a background share.
3. Each queue is served up to its share of capacity.
4. XR delay is a queueing *proxy*: remaining XR backlog divided by the XR
   service rate, capped at ``xr_delay_cap_s``. It is not a measured packet delay.
5. QoE = alpha * min(thr / thr_target, 1) + beta * delay_score, where
   delay_score is 1 when delay <= target and exp(-(delay - target)/target) after.

This is the NESXR 2026 model (``qoe.py``) vectorised over APs. The multi-class
model in ``multiclass.py`` generalises it to several traffic classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import TrafficConfig


@dataclass(frozen=True)
class TrafficOutcome:
    xr_throughput_bps: np.ndarray  # (N,) XR bits served this step / dt
    xr_delay_s: np.ndarray  # (N,) backlog/service-rate proxy
    qoe: np.ndarray  # (N,) in [0, 1]
    # further per-AP series, e.g. per-class throughput/delay/QoE/AoI
    extra: dict[str, np.ndarray] = field(default_factory=dict)


class XrQueueModel:
    def __init__(self, num_aps: int, cfg: TrafficConfig) -> None:
        self.cfg = cfg
        self.n = num_aps
        self.xr_backlog_bits = np.zeros(num_aps)
        self.bg_backlog_bits = np.zeros(num_aps)
        # cumulative accounting, used to check bit conservation
        self.xr_arrived_bits = np.zeros(num_aps)
        self.xr_served_bits = np.zeros(num_aps)
        self.bg_arrived_bits = np.zeros(num_aps)
        self.bg_served_bits = np.zeros(num_aps)

    def step(self, rate_mbps: np.ndarray) -> TrafficOutcome:
        c = self.cfg
        dt = c.step_duration_s
        xr_in = c.xr_arrival_mbps * 1e6 * dt
        bg_in = c.bg_arrival_mbps * 1e6 * dt
        self.xr_backlog_bits += xr_in
        self.bg_backlog_bits += bg_in
        self.xr_arrived_bits += xr_in
        self.bg_arrived_bits += bg_in

        cap_bps = np.maximum(rate_mbps, 0.0) * 1e6
        xr_cap_bps = c.xr_capacity_share * cap_bps
        bg_cap_bps = c.bg_capacity_share * cap_bps

        xr_served = np.minimum(self.xr_backlog_bits, xr_cap_bps * dt)
        self.xr_backlog_bits -= xr_served
        self.xr_served_bits += xr_served
        xr_thr_bps = xr_served / dt

        bg_served = np.minimum(self.bg_backlog_bits, bg_cap_bps * dt)
        self.bg_backlog_bits -= bg_served
        self.bg_served_bits += bg_served

        with np.errstate(divide="ignore", invalid="ignore"):
            delay = np.where(
                xr_cap_bps > 1e-9,
                np.minimum(self.xr_backlog_bits / xr_cap_bps, c.xr_delay_cap_s),
                c.xr_delay_cap_s,
            )

        r_star_bps = c.xr_target_throughput_mbps * 1e6
        d_star = c.xr_target_delay_s
        thr_ok = np.minimum(xr_thr_bps / r_star_bps, 1.0)
        lat_ok = np.where(delay <= d_star, 1.0, np.exp(-(delay - d_star) / d_star))
        qoe = c.qoe_throughput_weight * thr_ok + c.qoe_delay_weight * lat_ok
        return TrafficOutcome(xr_throughput_bps=xr_thr_bps, xr_delay_s=delay, qoe=qoe)

    def final_stats(self) -> dict[str, np.ndarray]:
        return {}

    def conservation_error_bits(self) -> float:
        """max |arrived - served - backlog| over APs and classes (should be ~0)."""
        xr = self.xr_arrived_bits - self.xr_served_bits - self.xr_backlog_bits
        bg = self.bg_arrived_bits - self.bg_served_bits - self.bg_backlog_bits
        return float(max(np.abs(xr).max(), np.abs(bg).max()))
