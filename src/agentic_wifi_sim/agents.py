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
* ``ccrl``: ``crl`` plus **link coordination** at layer 2. Every step each AP
  sends its proposed links (``link_intent``) to the APs it hears above
  ``coordination_rssi_dbm``. In a shared random priority order, an AP drops a
  proposed link that a higher-priority coordination neighbour already holds
  (keeping at least one link). This turns the neighbours' independent choices
  into a joint, conflict-free assignment, as multi-AP coordination does.
* ``ccrl_orch``: ``ccrl`` with the **QoS orchestrator** at layer 3: it protects
  APs whose QoE is low (throttle best-effort traffic there, raise their
  coordination priority), re-opens exploration where QoE suddenly drops, and
  hands defaults back once an AP is healthy.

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
    coordinated = False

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
        self.priority_weight = np.ones(self.n)  # layer 3 may raise it for protected APs
        # per-class reward weights of layer 1 (None = the traffic model's QoE)
        rw = dict(a.reward_class_weights)
        self.reward_w: dict[str, float] | None = rw or None
        self.traffic = None
        self.coord_bus = None
        if self.coordinated:
            self.prio_rng = np.random.default_rng([self.cfg.seed, realization, 0xC00D])
        if self.orchestrated:
            self.orchestrator = self.make_orchestrator()

    def attach(self, topo, traffic) -> None:
        self.traffic = traffic
        if self.coordinated:
            # who an AP coordinates with: the APs whose beacons it hears strongly enough
            mask = topo.neighbour_mask(self.cfg.agents.coordination_rssi_dbm)
            self.coord_bus = MessageBus(mask, self.cfg.agents.allowed_messages)
            self.coord_neighbours = [np.flatnonzero(mask[k] & (np.arange(self.n) != k)) for k in range(self.n)]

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
        if self.coordinated:
            self.links = self.coordinate(t, self.links)
        return self.links.copy()

    # ---------------------------------------------------------- layer 2: link coordination
    def coordinate(self, t: int, proposal: np.ndarray) -> np.ndarray:
        """One coordination round in a shared priority order.

        The order is a weighted random permutation (higher ``priority_weight`` is
        more likely to go first), drawn from a stream all APs share, so it is fair
        over time. With ``coordination_rule = "proposal"`` (default) each AP keeps
        the proposed links that no higher-priority coordination neighbour
        proposed; if none is left it keeps the link the fewest of them proposed.
        Only the proposals are exchanged. ``"grant"`` compares against the links
        already granted to higher-priority neighbours instead (conflict-free, but
        it needs their grants, which are not messaged).
        """
        a = self.cfg.agents
        size = int(a.link_intent_bytes)
        for i in range(self.n):
            delivered = self.coord_bus.broadcast(t, i, "link_intent", proposal[i].copy(), size)
            self._pending_overhead[i] += delivered * size * 8
        intents = np.zeros_like(proposal)
        for i in range(self.n):
            for m in self.coord_bus.collect(i, "link_intent"):
                intents[m.sender] = m.payload
        if "link_intent" not in self.coord_bus.allowed_kinds:
            return proposal  # policy forbids coordination: every AP acts alone
        u = self.prio_rng.random(self.n)
        order = np.argsort(-(np.log(u) / self.priority_weight), kind="stable")
        if a.coordination_rule == "proposal":
            # each AP decides alone from the proposals it received and the shared order
            rank = np.empty(self.n, dtype=int)
            rank[order] = np.arange(self.n)
            granted = np.zeros_like(proposal)
            for i in range(self.n):
                nb = self.coord_neighbours[i]
                nb = nb[rank[nb] < rank[i]]
                held = proposal[nb].sum(axis=0) if len(nb) else np.zeros(self.num_links)
                g = proposal[i] * (held == 0)
                if g.sum() == 0:
                    g = np.zeros(self.num_links, dtype=int)
                    g[int(np.argmin(held))] = 1
                granted[i] = g
            self.coord_changes = getattr(self, "coord_changes", 0) + int((granted != proposal).any(axis=1).sum())
            return granted
        granted = np.zeros_like(proposal)
        done = np.zeros(self.n, dtype=bool)
        for i in order:
            nb = self.coord_neighbours[i]
            nb = nb[done[nb]]
            held = granted[nb].sum(axis=0) if len(nb) else np.zeros(self.num_links)
            g = proposal[i] * (held == 0)
            if g.sum() == 0:
                g = np.zeros(self.num_links, dtype=int)
                g[int(np.argmin(held))] = 1
            granted[i] = g
            done[i] = True
        self.coord_changes = getattr(self, "coord_changes", 0) + int((granted != proposal).any(axis=1).sum())
        return granted

    def local_qoe(self, obs: Observation) -> np.ndarray:
        """Each AP's own QoE, weighted by the layer-1 reward weights."""
        if not self.reward_w:
            return obs.qoe
        num, den = np.zeros(self.n), 0.0
        for c, w in self.reward_w.items():
            if w > 0 and f"{c}_qoe" in obs.extra:
                num = num + w * obs.extra[f"{c}_qoe"]
                den += w
        return num / den if den > 0 else obs.qoe

    def reward(self, obs: Observation) -> np.ndarray:
        q = self.local_qoe(obs)
        if self.reward_mode == "local":
            return q
        # neighbour_min needs neighbours' QoE: exchanged as a qoe_summary message
        out = q.copy()
        for i in range(self.n):
            self.bus.broadcast(-1, i, "qoe_summary", float(q[i]), 4)
        for i in range(self.n):
            vals = [m.payload for m in self.bus.collect(i, "qoe_summary")]
            out[i] = min([q[i]] + vals)
        return out

    def set_intent(self, intent: str) -> None:
        """The operator's goal changed (scenario event): tell layer 3, if any."""
        orch = getattr(self, "orchestrator", None)
        if orch is not None and hasattr(orch, "set_intent"):
            orch.set_intent(intent)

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
        if self.coord_bus is not None:
            for k, v in self.coord_bus.audit().items():
                out[k] = out.get(k, 0.0) + v
        out["fed_rounds"] = float(self.rounds)
        if self.coordinated:
            out["coord_changed_links"] = float(getattr(self, "coord_changes", 0))
            self.coord_changes = 0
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


class CoordinatedRLScheme(ContextualRLScheme):
    """``crl`` plus layer-2 link coordination."""

    name = "ccrl"
    coordinated = True


class CoordinatedOrchestratedScheme(ContextualRLScheme):
    """``ccrl`` plus the layer-3 QoS orchestrator."""

    name = "ccrl_orch"
    coordinated = True
    orchestrated = True

    def make_orchestrator(self):
        return QosOrchestrator(self.cfg, self)


# ---------------------------------------------------------------- layer 3

class _UnlearnedCoordinatedScheme(ContextualRLScheme):
    """Layer-1 ablation: layer 2 link coordination over proposals that are not
    learned. Nothing learns, so no QoE messages are exchanged."""

    coordinated = True

    def propose(self, t: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def select(self, t: int) -> np.ndarray:
        self.links = self.coordinate(t, self.propose(t))
        return self.links.copy()

    def learn(self, t: int, obs: Observation) -> None:
        pass


class CoordinatedAllLinksScheme(_UnlearnedCoordinatedScheme):
    """Every AP always proposes every link; layer 2 resolves the conflicts."""

    name = "coord_all"

    def propose(self, t: int) -> np.ndarray:
        return np.ones((self.n, self.num_links), dtype=int)


class CoordinatedRandomScheme(_UnlearnedCoordinatedScheme):
    """Every AP proposes a random non-empty link set; layer 2 resolves the conflicts."""

    name = "coord_random"

    def propose(self, t: int) -> np.ndarray:
        draw = lambda k: self.rng.randint(0, 2, size=k)  # noqa: E731
        return np.array([_draw_nonempty(draw, self.num_links) for _ in range(self.n)])


@dataclass(frozen=True)
class Directive:
    step: int
    kind: str  # "set_fed_interval" | "boost_exploration" | "set_reward" | "set_class_share" | "set_priority"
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
        if d.kind == "set_class_share":
            # value: {"aps": [...], "class": name, "share": float or None (= default)}
            v = d.value if isinstance(d.value, dict) else {}
            aps = list(v.get("aps", []))
            if not aps or any(not (0 <= int(i) < self.n) for i in aps):
                return False, "invalid AP ids"
            if v.get("class") not in a.throttle_classes:
                return False, "only best-effort classes in throttle_classes may be changed"
            share = v.get("share")
            if share is not None and not (0.0 <= float(share) <= 1.0):
                return False, "share must be in [0, 1]"
            if share is not None and self.cfg.traffic_model == "multiclass":
                default = next(c.capacity_share for c in self.cfg.multiclass.classes if c.name == v["class"])
                if float(share) > default:
                    return False, "may lower a best-effort share, never raise it above its default"
            return True, ""
        if d.kind == "set_priority":
            v = d.value if isinstance(d.value, dict) else {}
            aps = list(v.get("aps", []))
            if not aps or any(not (0 <= int(i) < self.n) for i in aps):
                return False, "invalid AP ids"
            w = v.get("weight")
            if not isinstance(w, (int, float)) or not 1.0 <= float(w) <= a.max_priority_weight:
                return False, "priority weight must be in [1, max_priority_weight]"
            if float(w) > 1.0 and len(aps) > max(1, self.n // 2):
                return False, "may prioritise at most half of the APs at once"
            return True, ""
        if d.kind == "set_reward_weights":
            # value: {"weights": {class: weight}} for the layer-1 reward of every AP
            v = d.value if isinstance(d.value, dict) else {}
            w = v.get("weights")
            qoe_classes = self._qoe_classes()
            if not isinstance(w, dict) or not w:
                return False, "weights must be a non-empty mapping"
            if any(c not in qoe_classes for c in w):
                return False, f"weights may name only QoE classes {sorted(qoe_classes)}"
            if any(not isinstance(x, (int, float)) or not 0.0 <= float(x) <= 1.0 for x in w.values()):
                return False, "each weight must be in [0, 1]"
            if sum(float(x) for x in w.values()) <= 0:
                return False, "at least one weight must be positive"
            return True, ""
        if d.kind == "set_class_policy":
            # value: {"aps": [...], "priority": [class, ...], "shares": {class: share}}
            v = d.value if isinstance(d.value, dict) else {}
            aps = list(v.get("aps", []))
            if not aps or any(not (0 <= int(i) < self.n) for i in aps):
                return False, "invalid AP ids"
            if self.cfg.traffic_model != "multiclass":
                return False, "class policies need the multiclass traffic model"
            classes = {c.name: c for c in self.cfg.multiclass.classes}
            prio = list(v.get("priority", []))
            if any(c not in classes for c in prio) or len(set(prio)) != len(prio):
                return False, "priority must list distinct known classes"
            shares = v.get("shares", {}) or {}
            if not isinstance(shares, dict) or any(c not in classes for c in shares):
                return False, "shares may name only known classes"
            if any(not isinstance(x, (int, float)) or not 0.0 <= float(x) <= 1.0 for x in shares.values()):
                return False, "each share must be in [0, 1]"
            full = {c: float(shares.get(c, classes[c].capacity_share)) for c in classes}
            if sum(full.values()) > 1.0 + 1e-9:
                return False, "guaranteed shares may not add up to more than 1"
            for c, cc in classes.items():
                if cc.qoe != "none" and full[c] < a.min_realtime_share:
                    return False, f"every QoE class keeps at least {a.min_realtime_share} of the capacity"
            return True, ""
        return False, f"unknown directive {d.kind!r}"

    def _qoe_classes(self) -> set[str]:
        if self.cfg.traffic_model != "multiclass":
            return set()
        return {c.name for c in self.cfg.multiclass.classes if c.qoe != "none"}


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
        elif d.kind == "set_class_share":
            tr = self.scheme.traffic
            if tr is not None and hasattr(tr, "set_share"):
                tr.set_share(d.value["class"], [int(i) for i in d.value["aps"]], d.value.get("share"))
        elif d.kind == "set_priority":
            self.scheme.priority_weight[[int(i) for i in d.value["aps"]]] = float(d.value["weight"])
        elif d.kind == "set_reward_weights":
            self.scheme.reward_w = {c: float(w) for c, w in d.value["weights"].items()}
        elif d.kind == "set_class_policy":
            tr = self.scheme.traffic
            aps = [int(i) for i in d.value["aps"]]
            if tr is not None and hasattr(tr, "set_priority_order"):
                prio = list(d.value.get("priority", []))
                if prio:
                    tr.set_priority_order(prio, aps)
                else:
                    tr.reset_priority_order(aps)
                for c in tr.class_index:
                    tr.set_share(c, aps, (d.value.get("shares") or {}).get(c))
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


# Rule table of the intent-aware layer 3: one hand-written policy per intent the
# operator team anticipated. "shares" are guaranteed capacity shares (classes not
# named keep their default), "priority" the order spare capacity is handed out,
# "reward" the layer-1 reward weights. Intents missing here fall back to
# "balanced": a rule table only knows the intents it was written for.
INTENT_POLICIES: dict[str, dict] = {
    "balanced": {"shares": {"bg": 0.0}, "priority": [], "reward": None},
    "xr": {"shares": {"xr": 0.7, "dt": 0.1, "ai": 0.15, "bg": 0.0}, "priority": ["xr", "dt", "ai"],
           "reward": {"xr": 0.8, "dt": 0.1, "ai": 0.1}},
    "dt": {"shares": {"xr": 0.5, "dt": 0.25, "ai": 0.2, "bg": 0.0}, "priority": ["dt", "xr", "ai"],
           "reward": {"xr": 0.1, "dt": 0.8, "ai": 0.1}},
    "ai": {"shares": {"xr": 0.45, "dt": 0.1, "ai": 0.4, "bg": 0.0}, "priority": ["ai", "dt", "xr"],
           "reward": {"xr": 0.1, "dt": 0.1, "ai": 0.8}},
}


def policy_directives(t: int, n: int, intent: str, why: str, policy: dict | None = None) -> list[Directive]:
    """The directives that put a policy in place: ``policy`` if given, else the
    rule table's policy for ``intent``."""
    pol = policy or INTENT_POLICIES.get(intent, INTENT_POLICIES["balanced"])
    out = [Directive(t, "set_class_policy", {"aps": list(range(n)), "priority": list(pol.get("priority", [])),
                                             "shares": dict(pol.get("shares", {}))}, why)]
    if pol.get("reward"):
        out.append(Directive(t, "set_reward_weights", {"weights": dict(pol["reward"])}, why))
    return out


class QosOrchestrator(Orchestrator):
    """Layer 3 for ``ccrl_orch``: traffic-aware protection on a slow timescale.

    Every ``orchestrator_interval_steps`` it looks at each AP's mean QoE over the
    last window and

    * **protects** APs below ``qos_alarm_qoe``: lowers the guaranteed share of the
      best-effort classes there (the scheduler is work conserving, so best effort
      still gets any spare capacity) and raises their coordination priority;
    * **re-opens exploration** at APs whose QoE dropped by ``qoe_drop_alarm`` or
      more since the last window (the environment changed under them);
    * **releases** protected APs that are back above ``qos_restore_qoe``.

    Every directive goes through :class:`DirectiveValidator`.
    """

    def __init__(self, cfg: SimConfig, scheme: ContextualRLScheme) -> None:
        super().__init__(cfg, scheme)
        self.window: list[np.ndarray] = []
        self.prev: np.ndarray | None = None
        self.protected = np.zeros(scheme.n, dtype=bool)
        self.protected_steps = 0.0
        self.base_share: dict[str, float | None] = {c: None for c in cfg.agents.throttle_classes}

    def observe(self, t: int, obs: Observation) -> None:
        a = self.cfg.agents
        if a.qos_mode == "static":
            if t == 1 and (a.static_policy or a.static_policy_intent):  # one fixed policy, never changed
                for d in policy_directives(t, self.scheme.n, a.static_policy_intent, "fixed QoS policy",
                                           a.static_policy or None):
                    self.apply(d)
            elif t == 1:  # fixed policy: best effort loses its guaranteed share everywhere, nothing else
                for cls in a.throttle_classes:
                    self.apply(Directive(t, "set_class_share", {"aps": list(range(self.scheme.n)), "class": cls,
                                                                "share": a.throttled_share}, "fixed QoS policy"))
            return
        self.window.append(obs.qoe.copy())
        self.protected_steps += float(self.protected.sum())
        if t % a.orchestrator_interval_steps:
            return
        q = np.mean(self.window, axis=0)
        self.window = []
        n = self.scheme.n
        cap = max(1, n // 2)
        directives: list[Directive] = []

        low = [int(i) for i in np.argsort(q, kind="stable") if q[i] < a.qos_alarm_qoe and not self.protected[i]]
        room = cap - int(self.protected.sum())
        new = low[:max(room, 0)]
        if new:
            for cls in a.throttle_classes:
                directives.append(Directive(t, "set_class_share", {"aps": new, "class": cls, "share": a.throttled_share},
                                            "QoE below the alarm level: protect real-time classes"))
            if self.scheme.coordinated:
                directives.append(Directive(t, "set_priority", {"aps": new, "weight": a.protect_priority_weight},
                                            "QoE below the alarm level: coordination priority"))
        healed = [int(i) for i in np.flatnonzero(self.protected & (q >= a.qos_restore_qoe))]
        if healed:
            for cls in a.throttle_classes:
                directives.append(Directive(t, "set_class_share", {"aps": healed, "class": cls,
                                                                   "share": self.base_share.get(cls)},
                                            "QoE healthy again: restore defaults"))
            if self.scheme.coordinated:
                directives.append(Directive(t, "set_priority", {"aps": healed, "weight": 1.0}, "QoE healthy again"))
        if self.prev is not None:
            dropped = [int(i) for i in np.argsort(q - self.prev, kind="stable")
                       if q[i] < self.prev[i] - a.qoe_drop_alarm][:cap]
            if dropped:
                directives.append(Directive(t, "boost_exploration", dropped, "QoE dropped: environment changed"))
        self.prev = q
        for d in directives:
            if self.apply(d) and d.kind == "set_class_share":
                self.protected[d.value["aps"]] = d.value["share"] != self.base_share.get(d.value["class"])

    def audit(self) -> dict[str, float]:
        out = super().audit()
        out["protected_ap_share"] = self.protected_steps / max(1.0, self.cfg.num_steps * self.scheme.n)
        return out


class IntentOrchestrator(QosOrchestrator):
    """Layer 3 for ``ccrl_intent``: the QoS orchestrator plus intent-to-policy rules.

    At the start, and whenever the operator's intent changes, it looks the intent
    up in :data:`INTENT_POLICIES` and applies that policy at every AP (guaranteed
    shares, scheduling order, layer-1 reward weights). The adaptive protection of
    :class:`QosOrchestrator` keeps running on top.
    """

    def __init__(self, cfg: SimConfig, scheme: ContextualRLScheme) -> None:
        super().__init__(cfg, scheme)
        self.intent = cfg.agents.intent
        self.pending = True
        self.intent_changes = 0

    def set_intent(self, intent: str) -> None:
        if intent != self.intent:
            self.intent, self.pending = intent, True
            self.intent_changes += 1

    def apply_intent(self, t: int) -> None:
        known = self.intent in INTENT_POLICIES
        why = f"intent {self.intent!r}" + ("" if known else " has no rule: falling back to 'balanced'")
        for d in policy_directives(t, self.scheme.n, self.intent, why):
            self.apply(d)
        pol = INTENT_POLICIES.get(self.intent, INTENT_POLICIES["balanced"])
        self.base_share = {c: pol["shares"].get(c) for c in self.cfg.agents.throttle_classes}
        self.protected[:] = False
        self.pending = False

    def observe(self, t: int, obs: Observation) -> None:
        if self.pending:
            self.apply_intent(t)
        super().observe(t, obs)


class IntentOrchestratedScheme(ContextualRLScheme):
    """``ccrl`` with the intent-aware rule-based layer 3."""

    name = "ccrl_intent"
    coordinated = True
    orchestrated = True

    def make_orchestrator(self):
        return IntentOrchestrator(self.cfg, self)


class CoordinatedLLMScheme(ContextualRLScheme):
    """``ccrl`` with the LLM orchestrator, using the QoS orchestrator's levers."""

    name = "ccrl_llm"
    coordinated = True
    orchestrated = True

    def make_orchestrator(self):
        from .llm_orchestrator import LLMOrchestrator

        return LLMOrchestrator(self.cfg, self)


SCHEMES.update({
    "ccrl_llm": CoordinatedLLMScheme,
    "ccrl": CoordinatedRLScheme,
    "ccrl_orch": CoordinatedOrchestratedScheme,
    "ccrl_intent": IntentOrchestratedScheme,
    "coord_all": CoordinatedAllLinksScheme,
    "coord_random": CoordinatedRandomScheme,
    "crl": ContextualRLScheme,
    "cfl": FederatedContextualScheme,
    "cfl_orch": OrchestratedFederatedScheme,
    "cfl_llm": LLMOrchestratedScheme,
})
