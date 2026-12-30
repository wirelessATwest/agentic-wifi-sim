"""Multi-class traffic: per-class arrivals, queues, scheduler, delay, AoI and QoE.

Each AP keeps one FIFO queue per traffic class. Arrivals in a step form one
*message* per class, with its generation time stamped as the start of the step. Every step:

1. **Arrivals** are generated from a traffic-only random stream seeded by
   ``(seed, realization)``. Arrivals never depend on link decisions, so every
   scheme sees exactly the same traffic trace.
2. **Expiry**: with ``drop_expired`` a class drops messages whose deadline has passed.
3. **Scheduling**: each class gets up to ``capacity_share`` of the AP's bits
   this step. With ``work_conserving``, capacity left unused is offered to
   backlogged classes in ``priority`` order.
4. **Service** is FIFO within a class and spread evenly over the step, so a
   message finishing after a fraction ``f`` of the class's service this step
   completes at ``step_start + f * dt``. Delivery delays are therefore
   finer-grained than the step length.
5. **Metrics** per class: throughput, head-of-line (HOL) delay (age of the oldest
   waiting bit), the NESXR backlog/rate delay proxy, age of information (AoI) of the
   latest delivered update, and a per-step QoE score.

Accounting per AP and class: ``arrived = served + backlog + dropped``.

The model is still fluid within a step and has no MAC detail. Delays are
queueing delays at the AP only. They do not include processing, transport,
rendering or retransmissions.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .config import ClassConfig, SimConfig
from .traffic import TrafficOutcome

_TRAFFIC_STREAM = 0x7AF1C  # separates the traffic RNG stream from the scheme RNGs


def _score(x: np.ndarray, target: float) -> np.ndarray:
    """1 when x <= target, then exponential decay with scale ``target``."""
    return np.where(x <= target, 1.0, np.exp(-(x - target) / target))


class _ArrivalProcess:
    """Bits generated per AP per step for one class, plus 'is an update' flags."""

    def __init__(self, c: ClassConfig, n: int, dt: float, rng: np.random.Generator) -> None:
        self.c, self.n, self.dt, self.rng = c, n, dt, rng
        if c.arrival == "periodic" and c.period_s > 0:
            self.period_steps = max(1, int(round(c.period_s / dt)))
            self.phase = rng.integers(0, self.period_steps, size=n)
        if c.arrival == "onoff":
            p_on = c.mean_on_s / (c.mean_on_s + c.mean_off_s)
            self.on = rng.random(n) < p_on
            self.p_on_to_off = min(1.0, dt / c.mean_on_s)
            self.p_off_to_on = min(1.0, dt / c.mean_off_s)
            self.on_rate_bps = c.rate_mbps * 1e6 / p_on
        if c.arrival == "lognormal":
            # Steady-state start: time 0 falls in a length-biased gap (for a
            # log-normal, mu shifts by sigma^2), at a uniform position inside it.
            self.mu_iat = np.log(c.iat_median_s)
            gap = rng.lognormal(self.mu_iat + c.iat_sigma**2, c.iat_sigma, size=(n, c.num_sources))
            self.next_t = rng.random((n, c.num_sources)) * gap

    def draw(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        c, n, dt = self.c, self.n, self.dt
        is_update = np.zeros(n, dtype=bool)
        if c.arrival == "constant":
            bits = np.full(n, c.rate_mbps * 1e6 * dt)
        elif c.arrival == "poisson":
            bits = self.rng.poisson(c.rate_per_s * dt, size=n) * c.message_bits
        elif c.arrival == "periodic":
            bits = np.zeros(n)
            if c.period_s > 0:
                due = (k - self.phase) % self.period_steps == 0
                bits[due] += c.message_bits
                is_update |= due
            if c.event_rate_per_s > 0:
                events = self.rng.poisson(c.event_rate_per_s * dt, size=n)
                bits += events * c.event_bits
                is_update |= events > 0
        elif c.arrival == "lognormal":
            bits = np.zeros(n)
            t1 = (k + 1) * dt
            while (due := self.next_t < t1).any():
                ap, _ = np.nonzero(due)
                sizes = c.message_bits * np.exp(c.message_sigma * self.rng.standard_normal(ap.size))
                np.add.at(bits, ap, sizes)
                self.next_t[due] += self.rng.lognormal(self.mu_iat, c.iat_sigma, size=ap.size)
        else:  # onoff
            u = self.rng.random(n)
            turn_off = self.on & (u < self.p_on_to_off)
            turn_on = ~self.on & (u < self.p_off_to_on)
            self.on = (self.on & ~turn_off) | turn_on
            bits = np.where(self.on, self.on_rate_bps * dt, 0.0)
        return bits.astype(float), is_update


class MultiClassModel:
    def __init__(self, cfg: SimConfig, num_aps: int, realization: int) -> None:
        self.classes = cfg.multiclass.classes
        self.work_conserving = cfg.multiclass.work_conserving
        self.dt = cfg.traffic.step_duration_s
        self.n = n = num_aps
        C = len(self.classes)
        rng = np.random.default_rng([cfg.seed, realization, _TRAFFIC_STREAM])
        self.arrivals = [_ArrivalProcess(c, n, self.dt, rng) for c in self.classes]
        self.priority_order = sorted(range(C), key=lambda i: self.classes[i].priority)
        self.shares = np.array([c.capacity_share for c in self.classes])
        # per-AP guaranteed shares (layer 3 may lower a best-effort class) and
        # per-AP offered-load multipliers (scenario events)
        self.share = np.repeat(self.shares[:, None], n, axis=1)
        self.load_scale = np.ones((C, n))
        # per-AP order in which spare capacity is handed out (layer 3 may change it)
        self.order = np.repeat(np.array(self.priority_order)[:, None], n, axis=1)
        self.qoe_w = np.array([c.qoe_weight if c.qoe != "none" else 0.0 for c in self.classes])
        self.xr_idx = next((i for i, c in enumerate(self.classes) if c.name == "xr"), None)

        # queues[c][i] = deque of [gen_time_s, bits_left, is_update]
        self.queues = [[deque() for _ in range(n)] for _ in range(C)]
        self.backlog = np.zeros((C, n))
        self.arrived = np.zeros((C, n))
        self.served = np.zeros((C, n))
        self.dropped = np.zeros((C, n))
        self.last_update_gen = np.zeros((C, n))  # assume a fresh update at t = 0
        # delivery statistics (per message)
        self.msgs_done = np.zeros((C, n))
        self.msgs_late = np.zeros((C, n))  # delivered after the deadline, or dropped
        self.delay_sum = np.zeros((C, n))  # sum of message delays, s
        self.delay_max = np.zeros((C, n))
        self.k = 0  # steps completed
        self._injected = np.zeros((C, n))
        self.class_index = {c.name: i for i, c in enumerate(self.classes)}

    def inject(self, class_name: str, bits: np.ndarray) -> None:
        """Queue extra bits (e.g. federated model updates) at the start of the next step."""
        self._injected[self.class_index[class_name]] += bits

    def set_share(self, class_name: str, aps, share: float | None) -> None:
        """Set the guaranteed share of one class at some APs (None restores the default)."""
        c = self.class_index[class_name]
        aps = np.asarray(aps, dtype=int)
        self.share[c, aps] = self.shares[c] if share is None else share

    def set_priority_order(self, class_names, aps) -> None:
        """Set the spare-capacity order at some APs; classes not named keep their
        default relative order after the named ones."""
        named = [self.class_index[c] for c in class_names]
        rest = [c for c in self.priority_order if c not in named]
        self.order[:, np.asarray(aps, dtype=int)] = np.array(named + rest)[:, None]

    def reset_priority_order(self, aps) -> None:
        self.order[:, np.asarray(aps, dtype=int)] = np.array(self.priority_order)[:, None]

    def scale_load(self, class_name: str, aps, factor: float) -> None:
        """Multiply a class's offered bits at some APs from the next step on."""
        self.load_scale[self.class_index[class_name], np.asarray(aps, dtype=int)] = factor

    # ------------------------------------------------------------------
    def step(self, rate_mbps: np.ndarray) -> TrafficOutcome:
        dt, n, k = self.dt, self.n, self.k
        t0, t1 = k * dt, (k + 1) * dt
        C = len(self.classes)

        # 1) arrivals
        for c, proc in enumerate(self.arrivals):
            bits, upd = proc.draw(k)
            bits = bits * self.load_scale[c] + self._injected[c]
            self.backlog[c] += bits
            self.arrived[c] += bits
            for i in np.flatnonzero(bits > 0):
                self.queues[c][i].append([t0, float(bits[i]), bool(upd[i])])

        self._injected[:] = 0.0

        # 2) expiry
        for c, cc in enumerate(self.classes):
            if cc.deadline_s > 0 and cc.drop_expired:
                for i in range(n):
                    q = self.queues[c][i]
                    while q and t0 - q[0][0] >= cc.deadline_s:
                        _, b, _ = q.popleft()
                        self.backlog[c, i] -= b
                        self.dropped[c, i] += b
                        self.msgs_done[c, i] += 1
                        self.msgs_late[c, i] += 1

        # 3) scheduling (same arithmetic order as the NESXR qoe.py)
        cap_bps = np.maximum(rate_mbps, 0.0) * 1e6
        guaranteed_bps = self.share * cap_bps[None, :]
        alloc = np.minimum(self.backlog, guaranteed_bps * dt)
        if self.work_conserving:
            spare = cap_bps * dt - alloc.sum(axis=0)
            cols = np.arange(n)
            for rank in range(C):
                c = self.order[rank]
                extra = np.minimum(self.backlog[c, cols] - alloc[c, cols], np.maximum(spare, 0.0))
                alloc[c, cols] += extra
                spare -= extra

        # 4) FIFO service with completion times inside the step
        for c, cc in enumerate(self.classes):
            self.backlog[c] -= alloc[c]
            self.served[c] += alloc[c]
            for i in np.flatnonzero(alloc[c] > 0):
                budget = float(alloc[c, i])
                total = budget
                q = self.queues[c][i]
                while q and budget > 0:
                    msg = q[0]
                    if msg[1] <= budget + 1e-9:
                        budget -= msg[1]
                        q.popleft()
                        done_at = t0 + (1.0 - max(budget, 0.0) / total) * dt
                        delay = done_at - msg[0]
                        self.msgs_done[c, i] += 1
                        self.delay_sum[c, i] += delay
                        self.delay_max[c, i] = max(self.delay_max[c, i], delay)
                        if cc.deadline_s > 0 and delay > cc.deadline_s:
                            self.msgs_late[c, i] += 1
                        if msg[2]:
                            self.last_update_gen[c, i] = max(self.last_update_gen[c, i], msg[0])
                    else:
                        msg[1] -= budget
                        budget = 0.0

        # 5) metrics
        thr_bps = alloc / dt
        hol = np.zeros((C, n))
        for c in range(C):
            for i in range(n):
                q = self.queues[c][i]
                if q:
                    hol[c, i] = t1 - q[0][0]
        aoi = t1 - self.last_update_gen
        class_qoe = np.zeros((C, n))
        delay_for_qoe = np.zeros((C, n))
        extra: dict[str, np.ndarray] = {}
        for c, cc in enumerate(self.classes):
            if cc.delay_metric == "proxy":
                with np.errstate(divide="ignore", invalid="ignore"):
                    d = np.where(
                        guaranteed_bps[c] > 1e-9,
                        np.minimum(self.backlog[c] / guaranteed_bps[c], cc.delay_cap_s),
                        cc.delay_cap_s,
                    )
            else:
                d = np.minimum(hol[c], cc.delay_cap_s)
            delay_for_qoe[c] = d
            if cc.qoe == "xr":
                thr_ok = np.minimum(thr_bps[c] / (cc.target_throughput_mbps * 1e6), 1.0)
                q = cc.qoe_throughput_weight * thr_ok + cc.qoe_delay_weight * _score(d, cc.target_delay_s)
            elif cc.qoe == "freshness":
                q = _score(aoi[c], cc.target_aoi_s)
            elif cc.qoe == "deadline":
                q = _score(hol[c], cc.deadline_s)
            elif cc.qoe == "throughput":
                q = np.minimum(thr_bps[c] / (cc.target_throughput_mbps * 1e6), 1.0)
            else:
                q = np.zeros(n)
            class_qoe[c] = q
            extra[f"{cc.name}_thr_mbps"] = thr_bps[c] / 1e6
            extra[f"{cc.name}_delay_ms"] = d * 1000.0
            if cc.qoe != "none":
                extra[f"{cc.name}_qoe"] = q
            if cc.qoe == "freshness":
                extra[f"{cc.name}_aoi_ms"] = aoi[c] * 1000.0

        wsum = self.qoe_w.sum()
        qoe = (self.qoe_w[:, None] * class_qoe).sum(axis=0) / wsum if wsum > 0 else np.zeros(n)
        if self.xr_idx is not None:
            xr_thr, xr_delay = thr_bps[self.xr_idx], delay_for_qoe[self.xr_idx]
        else:
            xr_thr, xr_delay = np.zeros(n), np.zeros(n)
        self.k += 1
        return TrafficOutcome(xr_throughput_bps=xr_thr, xr_delay_s=xr_delay, qoe=qoe, extra=extra)

    # ------------------------------------------------------------------
    def conservation_error_bits(self) -> float:
        err = self.arrived - self.served - self.backlog - self.dropped
        queued = np.array([[sum(m[1] for m in q) for q in row] for row in self.queues])
        return float(max(np.abs(err).max(), np.abs(queued - self.backlog).max()))

    def final_stats(self) -> dict[str, np.ndarray]:
        """Per-AP statistics over the whole realization (each array shape (N,))."""
        T = max(self.k, 1) * self.dt
        out: dict[str, np.ndarray] = {}
        for c, cc in enumerate(self.classes):
            name = cc.name
            # messages still queued past their deadline count as misses
            late_waiting = np.zeros(self.n)
            waiting = np.zeros(self.n)
            if cc.deadline_s > 0:
                end = self.k * self.dt
                for i in range(self.n):
                    for m in self.queues[c][i]:
                        if end - m[0] > cc.deadline_s:
                            late_waiting[i] += 1
                            waiting[i] += 1
            done = self.msgs_done[c]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"{name}_offered_mbps"] = self.arrived[c] / T / 1e6
                out[f"{name}_delivered_mbps"] = self.served[c] / T / 1e6
                out[f"{name}_mean_msg_delay_ms"] = np.where(done > 0, self.delay_sum[c] / np.maximum(done, 1), np.nan) * 1000
                out[f"{name}_max_msg_delay_ms"] = self.delay_max[c] * 1000
                out[f"{name}_dropped_mbit"] = self.dropped[c] / 1e6
                if cc.deadline_s > 0:
                    denom = done + waiting
                    out[f"{name}_deadline_miss_ratio"] = np.where(
                        denom > 0, (self.msgs_late[c] + late_waiting) / np.maximum(denom, 1), 0.0
                    )
        return out


def make_traffic_model(cfg: SimConfig, realization: int):
    if cfg.traffic_model == "multiclass":
        return MultiClassModel(cfg, cfg.num_aps, realization)
    from .traffic import XrQueueModel

    return XrQueueModel(cfg.num_aps, cfg.traffic)
