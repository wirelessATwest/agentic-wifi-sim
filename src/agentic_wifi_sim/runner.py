"""Run a scheme over many realizations and collect per-AP results.

All schemes run on the same AP layouts (from ``cfg.seed``) and the same traffic
model, so their results are directly comparable. The per-step loop is::

    links = scheme.select(t)
    phy   = PhyModel.step(links)      # rates from links + interference
    tr    = XrQueueModel.step(rate)   # queues, XR throughput, delay proxy, QoE
    scheme.learn(t, observation)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import SimConfig
from .phy import PhyModel
from .schemes import Observation, make_scheme
from .topology import generate_layouts, topology_for
from .traffic import XrQueueModel

METRICS = ("rate_mbps", "xr_throughput_mbps", "xr_delay_ms", "qoe")


@dataclass
class RunResult:
    scheme: str
    config: SimConfig
    # time-averaged per-AP values, shape (realizations, N) per metric
    per_ap_mean: dict[str, np.ndarray]
    # optional per-step traces, shape (realizations, steps, N) per metric
    traces: dict[str, np.ndarray] | None = None
    max_conservation_error_bits: float = 0.0
    wall_time_s: float = 0.0
    realizations: list[int] = field(default_factory=list)


def run_realization(scheme, cfg: SimConfig, layouts: np.ndarray, r: int):
    """Simulate one realization; returns (series dict of (T, N) arrays, queue model)."""
    topo = topology_for(cfg, layouts, r)
    phy = PhyModel(topo, cfg.radio)
    queues = XrQueueModel(cfg.num_aps, cfg.traffic)
    scheme.reset(r, topo.neighbour_mask(cfg.radio.neighbour_rssi_threshold_dbm))

    T, N = cfg.num_steps, cfg.num_aps
    series = {m: np.zeros((T, N)) for m in METRICS}
    for t in range(1, T + 1):
        links = scheme.select(t)
        p = phy.step(links)
        q = queues.step(p.rate_mbps)
        scheme.learn(
            t,
            Observation(
                rate_mbps=p.rate_mbps,
                max_rate_mbps=p.max_rate_mbps,
                xr_throughput_bps=q.xr_throughput_bps,
                xr_delay_s=q.xr_delay_s,
                qoe=q.qoe,
            ),
        )
        series["rate_mbps"][t - 1] = p.rate_mbps
        series["xr_throughput_mbps"][t - 1] = q.xr_throughput_bps / 1e6
        series["xr_delay_ms"][t - 1] = q.xr_delay_s * 1000.0
        series["qoe"][t - 1] = q.qoe
    return series, queues


def run_scheme(
    name: str,
    cfg: SimConfig,
    realizations: list[int] | range | None = None,
    keep_traces: bool = False,
    progress: bool = False,
) -> RunResult:
    realizations = list(range(cfg.num_realizations) if realizations is None else realizations)
    layouts = generate_layouts(max(realizations) + 1, cfg.seed, cfg.radio)
    scheme = make_scheme(name, cfg)
    R, T, N = len(realizations), cfg.num_steps, cfg.num_aps

    per_ap_mean = {m: np.zeros((R, N)) for m in METRICS}
    traces = {m: np.zeros((R, T, N), dtype=np.float32) for m in METRICS} if keep_traces else None
    worst_err = 0.0
    t0 = time.perf_counter()
    for k, r in enumerate(realizations):
        series, queues = run_realization(scheme, cfg, layouts, r)
        for m in METRICS:
            per_ap_mean[m][k] = series[m].mean(axis=0)
            if traces is not None:
                traces[m][k] = series[m]
        worst_err = max(worst_err, queues.conservation_error_bits())
        if progress and (k + 1) % max(1, R // 10) == 0:
            print(f"  {name}: {k + 1}/{R} realizations", flush=True)
    return RunResult(
        scheme=name,
        config=cfg,
        per_ap_mean=per_ap_mean,
        traces=traces,
        max_conservation_error_bits=worst_err,
        wall_time_s=time.perf_counter() - t0,
        realizations=realizations,
    )
