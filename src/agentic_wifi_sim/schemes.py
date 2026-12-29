"""Link-activation schemes: Fixed, Random, RL (independent bandit) and FRL (FeMLA).

Every scheme implements the same two calls per time step::

    links = scheme.select(t)          # (N, L) binary, every row non-empty
    scheme.learn(t, observation)      # after the environment has stepped

so the runner, metrics and logging are shared and the schemes stay comparable.
``t`` counts from 1.

Random number streams (one per realization, seeded with ``seed + realization``)
follow the NESXR code so Fixed, Random and RL reproduce its logs exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import FairStrategy, SimConfig
from .phy import action_index, action_set


@dataclass(frozen=True)
class Observation:
    """What each AP sees after a step (all arrays shape (N,))."""

    rate_mbps: np.ndarray
    max_rate_mbps: np.ndarray
    xr_throughput_bps: np.ndarray
    xr_delay_s: np.ndarray
    qoe: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # per-class series
    num_interferers: np.ndarray | None = None  # APs sharing at least one link


class Scheme:
    name: str = "base"

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.num_links = cfg.radio.num_links
        self.actions = action_set(self.num_links)

    def reset(self, realization: int, neighbour_mask: np.ndarray) -> None:
        self.n = neighbour_mask.shape[0]
        self.neighbour_mask = neighbour_mask

    def attach(self, topo, traffic) -> None:
        """Called after ``reset``: the AP-side view of the radio (``topo``, used for
        beacon RSSI) and the traffic model (whose per-AP QoS settings layer 3 may change)."""

    def select(self, t: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def learn(self, t: int, obs: Observation) -> None:
        pass

    def overhead_bits(self) -> np.ndarray | None:
        """Bits per AP this scheme wants sent as learning/control traffic next step."""
        return None

    def audit(self) -> dict[str, float]:
        """Per-realization coordination statistics (messages, bytes, directives)."""
        return {}


class FixedScheme(Scheme):
    """Every AP always uses every link."""

    name = "fixed"

    def select(self, t: int) -> np.ndarray:
        return np.ones((self.n, self.num_links), dtype=int)


def _draw_nonempty(draw, num_links: int) -> np.ndarray:
    while True:
        cand = draw(num_links)
        if cand.sum() != 0:
            return np.asarray(cand, dtype=int)


class RandomScheme(Scheme):
    """Every AP picks a uniformly random non-empty link subset each step."""

    name = "random"

    def reset(self, realization: int, neighbour_mask: np.ndarray) -> None:
        super().reset(realization, neighbour_mask)
        self.rng = np.random.default_rng(self.cfg.seed + realization)

    def select(self, t: int) -> np.ndarray:
        draw = lambda k: self.rng.integers(0, 2, size=k)  # noqa: E731
        return np.stack([_draw_nonempty(draw, self.num_links) for _ in range(self.n)])


class _BanditScheme(Scheme):
    """Shared epsilon-greedy machinery with sample-average action values.

    Exploration probability is ``1/sqrt(t)``. Exploration draws a random
    non-empty link subset; exploitation picks the action with the highest
    (or, for loss-minimising variants, lowest) average reward.
    """

    minimise = False

    def reset(self, realization: int, neighbour_mask: np.ndarray) -> None:
        super().reset(realization, neighbour_mask)
        n_act = len(self.actions)
        self.rng = np.random.RandomState(self.cfg.seed + realization)
        # reward history per step, kept so averages are summed exactly as in
        # the original code (np.sum over the full column)
        self.reward_hist = np.zeros((self.n, self.cfg.num_steps, n_act))
        self.action_count = np.zeros((self.n, n_act))
        self.action_value = np.zeros((self.n, n_act))
        self.links = np.zeros((self.n, self.num_links), dtype=int)

    def select(self, t: int) -> np.ndarray:
        eps = 1.0 / np.sqrt(float(max(t, 1)))
        draw = lambda k: self.rng.randint(0, 2, size=k)  # noqa: E731
        for i in range(self.n):
            if float(self.rng.rand()) > eps:
                vals = self.action_value[i]
                a = int(np.argmin(vals)) if self.minimise else int(np.argmax(vals))
                self.links[i] = self.actions[a]
            else:
                self.links[i] = _draw_nonempty(draw, self.num_links)
        return self.links.copy()

    def _record(self, t: int, reward: np.ndarray) -> None:
        chosen = action_index(self.links)
        for i in range(self.n):
            a = int(chosen[i])
            self.reward_hist[i, t - 1, a] = float(reward[i])
            self.action_count[i, a] += 1.0
            self.action_value[i, a] = np.sum(self.reward_hist[i, :, a]) / self.action_count[i, a]


class RLScheme(_BanditScheme):
    """Independent RL: each AP learns from its own reward only."""

    name = "rl"

    def learn(self, t: int, obs: Observation) -> None:
        mode = self.cfg.learning.reward
        if mode == "qoe":
            reward = obs.qoe
        elif mode == "xr_throughput":
            reward = obs.xr_throughput_bps / 1e6
        else:
            reward = obs.rate_mbps
        self._record(t, reward)


class FRLScheme(_BanditScheme):
    """FeMLA: each AP learns from a global metric built from its neighbourhood.

    Local learning metric (LLM) per AP, then a global learning metric (GLM)
    over the AP and its interference neighbours:

    * MINIMAX:   LLM = QoE (or rate);  GLM = min over neighbourhood
    * AVG_FAIR:  LLM = max(delay - target, 0)^2 (or (max_rate - rate)^2);
                 GLM = mean, and the AP minimises it
    * PROP_FAIR: LLM = QoE (or rate);  GLM = mean of log(LLM)

    Only scalar metrics are exchanged; no model parameters are aggregated.
    The brief's terminology would call this neighbour-cooperative learning.
    """

    name = "frl"

    def reset(self, realization: int, neighbour_mask: np.ndarray) -> None:
        super().reset(realization, neighbour_mask)
        self.strategy = FairStrategy(self.cfg.learning.fair_strategy)
        self.minimise = self.strategy == FairStrategy.AVG_FAIR
        if self.cfg.learning.reward not in ("qoe", "rate"):
            raise ValueError("FRL supports reward 'qoe' or 'rate'")
        # neighbour lists in the original order: self first, then ascending
        self.neighbours = [
            [k] + [i for i in range(self.n) if i != k and neighbour_mask[k, i]]
            for k in range(self.n)
        ]

    def local_metric(self, obs: Observation) -> np.ndarray:
        s, mode = self.strategy, self.cfg.learning.reward
        if mode == "rate":
            if s == FairStrategy.AVG_FAIR:
                return (obs.max_rate_mbps - obs.rate_mbps) ** 2
            return obs.rate_mbps
        if s == FairStrategy.AVG_FAIR:
            gap = np.maximum(obs.xr_delay_s - self.cfg.traffic.xr_target_delay_s, 0.0)
            return gap**2
        return obs.qoe

    def global_metric(self, llm: np.ndarray) -> np.ndarray:
        glm = np.zeros(self.n)
        for k, nbrs in enumerate(self.neighbours):
            vals = [float(llm[i]) for i in nbrs]
            if self.strategy == FairStrategy.MINIMAX:
                glm[k] = float(np.min(vals))
            elif self.strategy == FairStrategy.AVG_FAIR:
                glm[k] = float(np.mean(vals))
            else:
                glm[k] = float(np.mean([np.log(max(v, 1e-12)) for v in vals]))
        return glm

    def learn(self, t: int, obs: Observation) -> None:
        self.last_llm = self.local_metric(obs)
        self.last_glm = self.global_metric(self.last_llm)
        self._record(t, self.last_glm)


SCHEMES: dict[str, type[Scheme]] = {
    "fixed": FixedScheme,
    "random": RandomScheme,
    "rl": RLScheme,
    "frl": FRLScheme,
}


def make_scheme(name: str, cfg: SimConfig) -> Scheme:
    from . import agents  # noqa: F401  (registers the agent schemes)

    try:
        return SCHEMES[name](cfg)
    except KeyError:
        raise ValueError(f"unknown scheme {name!r}; choose from {sorted(SCHEMES)}") from None
