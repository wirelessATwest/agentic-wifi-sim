"""Layer 1 AP agents, federated coordination (layer 2) and a rule-based orchestrator (layer 3).

Schemes registered here:

* ``crl``: independent **contextual** RL. Each AP agent keeps a linear value
  model per link action over its *local* state (QoE, per-class QoE, XR delay,
  rate ratio, interference) and acts epsilon-greedily on it.
* ``cfl``: ``crl`` plus **federated averaging** (FedAvg). Every
  ``fed_interval_steps`` each AP sends its model parameters to its neighbours
  through the :class:`~agentic_wifi_sim.coordination.MessageBus`, then replaces
  its model with the sample-weighted average of its own and the received ones.
  This is parameter-based federated learning, unlike FeMLA (``frl``) which
  shares scalar metrics.
* ``cfl_orch``: ``cfl`` with the rule-based layer-3 orchestrator, the baseline
  for the LLM orchestrator.
* ``cfl_llm``: ``cfl`` with the LLM orchestrator. Same directives, same validator.

Agents only see their own observation row; anything shared goes through the
message bus and is logged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig
from .coordination import MessageBus, fedavg
from .phy import action_index
from .schemes import SCHEMES, Observation, Scheme, _draw_nonempty


# ---------------------------------------------------------------- features

def local_features(obs: Observation | None, n: int, class_qoe_keys: list[str]) -> np.ndarray:
    """(N, F) feature matrix built from each AP's own observation only.

    [bias, QoE, per-class QoE..., XR delay / 1 s, rate / max rate, interferer share]
    Before the first observation every feature but the bias is 0.
    """
    f = 5 + len(class_qoe_keys)
    x = np.zeros((n, f))
    x[:, 0] = 1.0
    if obs is None:
        return x
    x[:, 1] = obs.qoe
    for k, key in enumerate(class_qoe_keys):
        x[:, 2 + k] = obs.extra.get(key, 0.0)
    c = 2 + len(class_qoe_keys)
    x[:, c] = np.minimum(obs.xr_delay_s, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        x[:, c + 1] = np.where(obs.max_rate_mbps > 0, obs.rate_mbps / obs.max_rate_mbps, 0.0)
    if obs.num_interferers is not None and n > 1:
        x[:, c + 2] = obs.num_interferers / (n - 1)
    return x


def class_qoe_keys(cfg: SimConfig) -> list[str]:
    if cfg.traffic_model != "multiclass":
        return []
    return [f"{c.name}_qoe" for c in cfg.multiclass.classes if c.qoe != "none"]


# ---------------------------------------------------------------- layer 1

class ContextualRLScheme(Scheme):
    """Independent contextual bandit per AP (layer 1 only)."""

    name = "crl"
    federated = False
    orchestrated = False

    def reset(self, realization: int, neighbour_mask: np.ndarray) -> None:
        super().reset(realization, neighbour_mask)
        a = self.cfg.agents
        self.rng = np.random.RandomState(self.cfg.seed + realization)
        self.keys = class_qoe_keys(self.cfg)
        self.n_feat = 5 + len(self.keys)
        n_act = len(self.actions)
        self.weights = np.zeros((self.n, n_act, self.n_feat))  # Q(s, a) = w_a . x
        self.samples = np.zeros(self.n)  # updates since the last aggregation
        self.features = local_features(None, self.n, self.keys)
        self.links = np.zeros((self.n, self.num_links), dtype=int)
        self.eps_boost = np.zeros(self.n)  # orchestrator-set exploration, steps left
        self.eps_boost_value = a.exploration_boost
        self.fed_interval = a.fed_interval_steps
        self.bus = MessageBus(neighbour_mask, a.allowed_messages)
        self.rounds = 0
        self._pending_overhead = np.zeros(self.n)
        self.neighbours = [np.flatnonzero(neighbour_mask[k]) for k in range(self.n)]
        self.reward_mode = a.reward  # layer 3 may switch it
        if self.orchestrated:
            self.orchestrator = self.make_orchestrator()

    def make_orchestrator(self):
        return RuleBasedOrchestrator(self.cfg, self)

    def epsilon(self, t: int) -> np.ndarray:
        base = max(1.0 / np.sqrt(float(max(t, 1))), self.cfg.agents.exploration_floor)
        return np.where(self.eps_boost > 0, np.maximum(base, self.eps_boost_value), base)

    def select(self, t: int) -> np.ndarray:
        eps = self.epsilon(t)
        q = np.einsum("naf,nf->na", self.weights, self.features)
        draw = lambda k: self.rng.randint(0, 2, size=k)  # noqa: E731
        for i in range(self.n):
            if float(self.rng.rand()) > eps[i]:
                self.links[i] = self.actions[int(np.argmax(q[i]))]
            else:
                self.links[i] = _draw_nonempty(draw, self.num_links)
        self.eps_boost = np.maximum(self.eps_boost - 1, 0)
        return self.links.copy()

    def reward(self, obs: Observation) -> np.ndarray:
        if self.reward_mode == "local":
            return obs.qoe
        # neighbour_min needs neighbours' QoE: exchanged as a qoe_summary message
        out = obs.qoe.copy()
        for i in range(self.n):
            self.bus.broadcast(-1, i, "qoe_summary", float(obs.qoe[i]), 4)
        for i in range(self.n):
            vals = [m.payload for m in self.bus.collect(i, "qoe_summary")]
            out[i] = min([obs.qoe[i]] + vals)
        return out

    def learn(self, t: int, obs: Observation) -> None:
        r = self.reward(obs)
        a_idx = action_index(self.links)
        lr = self.cfg.agents.learning_rate
        for i in range(self.n):
            w = self.weights[i, a_idx[i]]
            x = self.features[i]
            w += lr * (r[i] - w @ x) * x
        self.samples += 1
        self.features = local_features(obs, self.n, self.keys)
        if self.federated and t % self.fed_interval == 0:
            self.federate(t)
        if self.orchestrated:
            self.orchestrator.observe(t, obs)

    # ---------------------------------------------------------- layer 2
    def federate(self, t: int) -> None:
        size = int(self.weights[0].size * self.cfg.agents.bytes_per_param)
        for i in range(self.n):
            delivered = self.bus.broadcast(t, i, "model_update", (self.weights[i].copy(), self.samples[i]), size)
            self._pending_overhead[i] += delivered * size * 8
        new = self.weights.copy()
        for i in range(self.n):
            msgs = self.bus.collect(i, "model_update")
            if not msgs:
                continue
            ws = [self.weights[i]] + [m.payload[0] for m in msgs]
            cs = [self.samples[i]] + [m.payload[1] for m in msgs]
            new[i] = fedavg(ws, cs)
        self.weights = new
        self.samples[:] = 0
        self.rounds += 1

    def overhead_bits(self) -> np.ndarray | None:
        if not self.cfg.agents.fl_overhead_class:
            return None
        out, self._pending_overhead = self._pending_overhead, np.zeros(self.n)
        return out

    def audit(self) -> dict[str, float]:
        out = self.bus.audit()
        out["fed_rounds"] = float(self.rounds)
        if self.orchestrated:
            out.update(self.orchestrator.audit())
        return out


class FederatedContextualScheme(ContextualRLScheme):
    name = "cfl"
    federated = True


class OrchestratedFederatedScheme(ContextualRLScheme):
    name = "cfl_orch"
    federated = True
    orchestrated = True


class LLMOrchestratedScheme(ContextualRLScheme):
    """``cfl`` with the LLM orchestrator (``llm_orchestrator.py``) at layer 3."""

    name = "cfl_llm"
    federated = True
    orchestrated = True

    def make_orchestrator(self):
        from .llm_orchestrator import LLMOrchestrator

        return LLMOrchestrator(self.cfg, self)


# ---------------------------------------------------------------- layer 3

@dataclass(frozen=True)
class Directive:
    step: int
    kind: str  # "set_fed_interval" | "boost_exploration" | "set_reward"
    value: object
    reason: str


class DirectiveValidator:
    """Checks every layer-3 directive against hard limits before it is applied.

    The LLM orchestrator of step 4 will go through the same validator.
    """

    def __init__(self, cfg: SimConfig, n: int) -> None:
        self.cfg, self.n = cfg, n

    def validate(self, d: Directive) -> tuple[bool, str]:
        a = self.cfg.agents
        if d.kind == "set_fed_interval":
            v = d.value
            if not isinstance(v, (int, np.integer)):
                return False, "interval must be an integer"
            if not a.min_fed_interval_steps <= v <= a.max_fed_interval_steps:
                return False, "interval out of bounds"
            return True, ""
        if d.kind == "boost_exploration":
            aps = list(d.value)
            if not aps or any(not (0 <= int(i) < self.n) for i in aps):
                return False, "invalid AP ids"
            if len(aps) > max(1, self.n // 2):
                return False, "may boost at most half of the APs at once"
            return True, ""
        if d.kind == "set_reward":
            if d.value not in ("local", "neighbour_min"):
                return False, "reward must be 'local' or 'neighbour_min'"
            if d.value == "neighbour_min" and "qoe_summary" not in a.allowed_messages:
                return False, "privacy policy does not allow qoe_summary messages"
            return True, ""
        return False, f"unknown directive {d.kind!r}"


class Orchestrator:
    """Applies validated directives to a scheme and keeps the decision log."""

    def __init__(self, cfg: SimConfig, scheme: ContextualRLScheme) -> None:
        self.cfg, self.scheme = cfg, scheme
        self.validator = DirectiveValidator(cfg, scheme.n)
        self.applied: list[Directive] = []
        self.rejected: list[tuple[Directive, str]] = []

    def observe(self, t: int, obs: Observation) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def apply(self, d: Directive) -> bool:
        ok, why = self.validator.validate(d)
        if not ok:
            self.rejected.append((d, why))
            return False
        if d.kind == "set_fed_interval":
            self.scheme.fed_interval = int(d.value)
        elif d.kind == "boost_exploration":
            self.scheme.eps_boost[[int(i) for i in d.value]] = self.cfg.agents.exploration_boost_steps
        elif d.kind == "set_reward":
            self.scheme.reward_mode = str(d.value)
        self.applied.append(d)
        return True

    def audit(self) -> dict[str, float]:
        return {
            "directives_applied": float(len(self.applied)),
            "directives_rejected": float(len(self.rejected)),
            "final_fed_interval": float(self.scheme.fed_interval),
        }


class RuleBasedOrchestrator(Orchestrator):
    """Layer 3 baseline: every ``orchestrator_interval_steps`` it looks at
    network-level summaries and

    * halves the federation interval when worst-user QoE falls below the alarm
      threshold or has dropped since the last check (coordinate more), and
      doubles it while QoE is healthy and stable (save overhead);
    * boosts exploration for the APs below the alarm threshold, so they
      reconsider their policy (the "reflection" behaviour in the brief).
    """

    def __init__(self, cfg: SimConfig, scheme: ContextualRLScheme) -> None:
        super().__init__(cfg, scheme)
        self.window: list[np.ndarray] = []
        self.prev_worst: float | None = None

    def observe(self, t: int, obs: Observation) -> None:
        a = self.cfg.agents
        self.window.append(obs.qoe.copy())
        if t % a.orchestrator_interval_steps:
            return
        mean_qoe = np.mean(self.window, axis=0)
        self.window = []
        worst = float(mean_qoe.min())
        directives = []
        cur = self.scheme.fed_interval
        dropped = self.prev_worst is not None and worst < self.prev_worst - 0.05
        if worst < a.qoe_alarm_threshold or dropped:
            directives.append(Directive(t, "set_fed_interval", int(max(cur // 2, a.min_fed_interval_steps)),
                                        f"worst-user QoE {worst:.2f}"))
            low = np.argsort(mean_qoe)[: max(1, self.scheme.n // 4)]
            low = [int(i) for i in low if mean_qoe[i] < a.qoe_alarm_threshold]
            if low:
                directives.append(Directive(t, "boost_exploration", low, "QoE below alarm threshold"))
        elif self.prev_worst is not None and abs(worst - self.prev_worst) < 0.02:
            directives.append(Directive(t, "set_fed_interval", int(min(cur * 2, a.max_fed_interval_steps)),
                                        "QoE healthy and stable"))
        self.prev_worst = worst
        for d in directives:
            self.apply(d)


SCHEMES.update({
    "crl": ContextualRLScheme,
    "cfl": FederatedContextualScheme,
    "cfl_orch": OrchestratedFederatedScheme,
    "cfl_llm": LLMOrchestratedScheme,
})
