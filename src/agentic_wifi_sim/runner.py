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
from .topology import build_topology, generate_layouts, rx_power_dbm_at, topology_for
from .multiclass import make_traffic_model

METRICS = ("rate_mbps", "xr_throughput_mbps", "xr_delay_ms", "qoe")


@dataclass
class RunResult:
    scheme: str
    config: SimConfig
    # time-averaged per-AP values, shape (realizations, N) per metric. Besides
    # METRICS this holds any per-class series of the traffic model, and its
    # end-of-realization statistics under "final_<name>".
    per_ap_mean: dict[str, np.ndarray]
    # optional per-step traces, shape (realizations, steps, N) per metric
    traces: dict[str, np.ndarray] | None = None
    max_conservation_error_bits: float = 0.0
    wall_time_s: float = 0.0
    realizations: list[int] = field(default_factory=list)
    # per-realization coordination audit (messages, bytes, directives), if any
    audit: dict[str, list[float]] = field(default_factory=dict)


_EVENT_STREAM = 0xE7E47


def hotspot_aps(cfg: SimConfig, topo, r: int, event) -> np.ndarray:
    """A random AP plus its strongest-heard neighbours: ``ap_fraction`` of the APs."""
    n = cfg.num_aps
    rng = np.random.default_rng([cfg.seed, r, _EVENT_STREAM, event.step])
    centre = int(rng.integers(n))
    k = max(1, int(round(event.ap_fraction * n)))
    power = topo.ap_to_ap_dbm()[centre].copy()
    power[centre] = np.inf
    return np.sort(np.argsort(-power, kind="stable")[:k])


class _Scenario:
    """Applies a realization's events; the same changes for every scheme."""

    def __init__(self, cfg: SimConfig, topo, r: int, scheme=None) -> None:
        self.cfg, self.topo, self.r, self.scheme = cfg, topo, r, scheme
        self.intent = cfg.agents.intent
        self.by_step: dict[int, list] = {}
        for e in cfg.events:
            self.by_step.setdefault(e.step, []).append(e)
        self.first_step = min(self.by_step) if self.by_step else None
        self.foreign_xy = np.zeros((0, 2))
        self.foreign_links = np.zeros((0, cfg.radio.num_links), dtype=int)

    def rng(self, e) -> np.random.Generator:
        return np.random.default_rng([self.cfg.seed, self.r, _EVENT_STREAM, e.step, len(e.kind)])

    def apply(self, t: int, phy: PhyModel, queues) -> PhyModel:
        radio = self.cfg.radio
        for e in self.by_step.get(t, ()):
            if e.kind == "traffic_scale":
                queues.scale_load(e.class_name, hotspot_aps(self.cfg, self.topo, self.r, e), e.factor)
                continue
            if e.kind == "intent":
                self.intent = e.intent
                if self.scheme is not None and hasattr(self.scheme, "set_intent"):
                    self.scheme.set_intent(e.intent)
                continue
            rng = self.rng(e)
            if e.kind == "foreign_aps":
                xy = np.column_stack([rng.uniform(0, radio.area_x_m, e.count), rng.uniform(0, radio.area_y_m, e.count)])
                links = np.zeros((e.count, radio.num_links), dtype=int)
                for f in range(e.count):
                    while links[f].sum() == 0:
                        links[f] = rng.integers(0, 2, radio.num_links)
                self.foreign_xy = np.vstack([self.foreign_xy, xy])
                self.foreign_links = np.vstack([self.foreign_links, links])
            elif e.kind == "sta_move":
                n = self.cfg.num_aps
                k = max(1, int(round(e.ap_fraction * n)))
                movers = rng.choice(n, size=k, replace=False)
                ang = rng.uniform(0, 2 * np.pi, k)
                rad = e.distance_m * np.sqrt(rng.uniform(0, 1, k))
                sta = self.topo.sta_xy_m.copy()
                sta[movers] = self.topo.ap_xy_m[movers] + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
                sta[:, 0] = np.clip(sta[:, 0], 0, radio.area_x_m)
                sta[:, 1] = np.clip(sta[:, 1], 0, radio.area_y_m)
                self.topo = build_topology(self.topo.ap_xy_m, radio, sta)
                phy = PhyModel(self.topo, radio)
            if len(self.foreign_xy):
                p_mw = 10.0 ** (rx_power_dbm_at(self.topo.sta_xy_m, self.foreign_xy, radio) / 10.0)
                phy.external_mw = p_mw @ self.foreign_links
        return phy


def intent_weights(cfg: SimConfig) -> dict[str, dict[str, float]]:
    """Per-intent utility weights over the QoE-bearing classes."""
    from .config import INTENT_UTILITY

    default = {c.name: c.qoe_weight for c in cfg.multiclass.classes if c.qoe != "none"}
    return {k: (default if v == "default" else v) for k, v in INTENT_UTILITY.items()}


def intent_utility(weights, intent: str, extra: dict[str, np.ndarray], qoe: np.ndarray) -> np.ndarray:
    w = weights[intent]
    num = np.zeros_like(qoe)
    den = 0.0
    for c, wc in w.items():
        if f"{c}_qoe" in extra and wc > 0:
            num = num + wc * extra[f"{c}_qoe"]
            den += wc
    return num / den if den > 0 else qoe


def run_realization(scheme, cfg: SimConfig, layouts: np.ndarray, r: int):
    """Simulate one realization; returns (series dict of (T, N) arrays, queue model)."""
    topo = topology_for(cfg, layouts, r)
    phy = PhyModel(topo, cfg.radio)
    queues = make_traffic_model(cfg, r)
    scheme.reset(r, topo.neighbour_mask(cfg.radio.neighbour_rssi_threshold_dbm))
    scheme.attach(topo, queues)
    scenario = _Scenario(cfg, topo, r, scheme)

    T, N = cfg.num_steps, cfg.num_aps
    fl_class = cfg.agents.fl_overhead_class
    series = {m: np.zeros((T, N)) for m in METRICS}
    utility = intent_weights(cfg) if cfg.traffic_model == "multiclass" else None
    if utility is not None:
        series["intent_qoe"] = np.zeros((T, N))
    for t in range(1, T + 1):
        if scenario.by_step:
            phy = scenario.apply(t, phy, queues)
        if fl_class:
            extra_bits = scheme.overhead_bits()
            if extra_bits is not None:
                queues.inject(fl_class, extra_bits)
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
                extra=q.extra,
                num_interferers=p.num_interferers,
            ),
        )
        for key, val in q.extra.items():
            if key not in series:
                series[key] = np.zeros((T, N))
            series[key][t - 1] = val
        series["rate_mbps"][t - 1] = p.rate_mbps
        series["xr_throughput_mbps"][t - 1] = q.xr_throughput_bps / 1e6
        series["xr_delay_ms"][t - 1] = q.xr_delay_s * 1000.0
        series["qoe"][t - 1] = q.qoe
        if utility is not None:
            series["intent_qoe"][t - 1] = intent_utility(utility, scenario.intent, q.extra, q.qoe)
    if scenario.first_step is not None and utility is not None:
        post = series["intent_qoe"][scenario.first_step - 1:]
        series["post_event_intent_qoe"] = np.broadcast_to(post.mean(axis=0), (T, N)).copy()
    if scenario.first_step is not None:
        # QoE after the first change, shown as a full-length series whose mean is the post-event mean
        post = series["qoe"][scenario.first_step - 1:]
        series["post_event_qoe"] = np.broadcast_to(post.mean(axis=0), (T, N)).copy()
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

    per_ap_mean: dict[str, np.ndarray] = {}
    traces: dict[str, np.ndarray] | None = {} if keep_traces else None
    worst_err = 0.0
    audit: dict[str, list[float]] = {}
    t0 = time.perf_counter()
    for k, r in enumerate(realizations):
        series, queues = run_realization(scheme, cfg, layouts, r)
        for m, s in series.items():
            per_ap_mean.setdefault(m, np.zeros((R, N)))[k] = s.mean(axis=0)
            if traces is not None:
                traces.setdefault(m, np.zeros((R, T, N), dtype=np.float32))[k] = s
        finals = queues.final_stats()
        for m, v in finals.items():
            per_ap_mean.setdefault(f"final_{m}", np.zeros((R, N)))[k] = v
        if "bg_offered_mbps" in finals:
            off = finals["bg_offered_mbps"]
            per_ap_mean.setdefault("bg_delivery_ratio", np.zeros((R, N)))[k] = np.where(
                off > 0, finals["bg_delivered_mbps"] / np.maximum(off, 1e-12), 1.0)
        worst_err = max(worst_err, queues.conservation_error_bits())
        for key, val in scheme.audit().items():
            audit.setdefault(key, []).append(val)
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
        audit=audit,
    )
