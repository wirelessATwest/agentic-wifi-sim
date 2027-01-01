"""Simulation configuration.

Every scheme (Fixed, Random, RL, FRL and later agentic schemes) reads its
parameters from one ``SimConfig`` object, so all schemes are always compared
under the same radio, traffic and QoE settings. Units are part of every field
name (``_dbm``, ``_mhz``, ``_mbps``, ``_s``, ``_m``).

The defaults reproduce Table 1 of the NESXR 2026 FeMLA paper.
"""

from __future__ import annotations

import json
import math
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
    # "standard": SINR = P / (N0 + I). "nesxr": interference multiplied by the
    # link width in MHz, P / (N0 + W * I), as in the NESXR 2026 code (kept only to
    # reproduce those logs; see docs/MODEL.md)
    interference_scaling: str = "standard"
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
class ClassConfig:
    """One application traffic class in the multi-class traffic model.

    Arrival processes (bits are generated per AP, per step):

    * ``constant``: ``rate_mbps`` every step.
    * ``poisson``: Poisson(``rate_per_s`` * dt) messages of ``message_bits`` each.
    * ``periodic``: one ``message_bits`` update every ``period_s`` (random phase
      per AP), plus event-triggered updates of ``event_bits`` at
      ``event_rate_per_s`` (Poisson).
    * ``onoff``: two-state Markov source with mean ON/OFF durations
      ``mean_on_s``/``mean_off_s``; long-run mean rate ``rate_mbps``.
    * ``lognormal``: ``num_sources`` independent users per AP. Each sends messages
      separated by log-normal gaps (median ``iat_median_s``, log-std ``iat_sigma``)
      with log-normal sizes (median ``message_bits``, log-std ``message_sigma``).
      Sources start in steady state, so short runs see the long-run rate.

    QoE kinds (per-step score in [0, 1]):

    * ``xr``: ``w_thr * min(thr / target_thr, 1) + w_delay * delay_score``
    * ``freshness``: age-of-information score against ``target_aoi_s``
    * ``deadline``: head-of-line delay score against ``deadline_s``
    * ``throughput``: ``min(thr / target_thr, 1)``
    * ``none``: not part of QoE (e.g. learning/control overhead)

    where ``score(x, target) = 1`` if ``x <= target`` else ``exp(-(x - target)/target)``.
    """

    name: str
    arrival: str = "constant"
    rate_mbps: float = 0.0
    rate_per_s: float = 0.0
    message_bits: float = 0.0
    period_s: float = 0.0
    event_rate_per_s: float = 0.0
    event_bits: float = 0.0
    mean_on_s: float = 0.0
    mean_off_s: float = 0.0
    num_sources: int = 1
    iat_median_s: float = 0.0
    iat_sigma: float = 0.0
    message_sigma: float = 0.0
    capacity_share: float = 0.0  # guaranteed fraction of the AP rate
    priority: int = 0  # lower is served first when spare capacity is shared
    deadline_s: float = 0.0  # 0 means no deadline
    drop_expired: bool = False  # drop bits whose deadline has passed
    qoe: str = "none"
    qoe_weight: float = 0.0  # weight in the AP's combined QoE
    target_throughput_mbps: float = 0.0
    target_delay_s: float = 0.0
    target_aoi_s: float = 0.0
    qoe_throughput_weight: float = 0.6
    qoe_delay_weight: float = 0.4
    delay_metric: str = "hol"  # "hol" (head-of-line age) or "proxy" (backlog/rate, NESXR)
    delay_cap_s: float = 1.0
    is_overhead: bool = False  # learning/control traffic, reported separately

    def __post_init__(self) -> None:
        if self.arrival not in ("constant", "poisson", "periodic", "onoff", "lognormal"):
            raise ValueError(f"{self.name}: unknown arrival {self.arrival!r}")
        if self.qoe not in ("xr", "freshness", "deadline", "throughput", "none"):
            raise ValueError(f"{self.name}: unknown qoe {self.qoe!r}")
        if self.delay_metric not in ("hol", "proxy"):
            raise ValueError(f"{self.name}: unknown delay_metric {self.delay_metric!r}")
        if self.arrival == "periodic" and self.period_s <= 0 and self.event_rate_per_s <= 0:
            raise ValueError(f"{self.name}: periodic class needs period_s or event_rate_per_s")
        if self.arrival == "onoff" and (self.mean_on_s <= 0 or self.mean_off_s <= 0):
            raise ValueError(f"{self.name}: onoff class needs mean_on_s and mean_off_s")
        if self.arrival == "lognormal":
            if self.iat_median_s <= 0 or self.message_bits <= 0 or self.num_sources < 1:
                raise ValueError(f"{self.name}: lognormal class needs iat_median_s, message_bits and num_sources")
            if self.iat_sigma < 0 or self.message_sigma < 0:
                raise ValueError(f"{self.name}: iat_sigma and message_sigma must be non-negative")
        if self.qoe == "freshness" and self.target_aoi_s <= 0:
            raise ValueError(f"{self.name}: freshness QoE needs target_aoi_s")
        if self.qoe == "deadline" and self.deadline_s <= 0:
            raise ValueError(f"{self.name}: deadline QoE needs deadline_s")
        if self.qoe in ("xr", "throughput") and self.target_throughput_mbps <= 0:
            raise ValueError(f"{self.name}: {self.qoe} QoE needs target_throughput_mbps")
        if self.qoe == "xr" and self.target_delay_s <= 0:
            raise ValueError(f"{self.name}: xr QoE needs target_delay_s")
        if self.capacity_share < 0 or self.qoe_weight < 0:
            raise ValueError(f"{self.name}: shares and weights must be non-negative")

    def mean_rate_mbps(self) -> float:
        """Long-run offered load of this class."""
        if self.arrival in ("constant", "onoff"):
            return self.rate_mbps
        if self.arrival == "poisson":
            return self.rate_per_s * self.message_bits / 1e6
        if self.arrival == "lognormal":
            mean_bits = self.message_bits * math.exp(self.message_sigma**2 / 2)
            mean_iat = self.iat_median_s * math.exp(self.iat_sigma**2 / 2)
            return self.num_sources * mean_bits / mean_iat / 1e6
        periodic = self.message_bits / self.period_s if self.period_s > 0 else 0.0
        return (periodic + self.event_rate_per_s * self.event_bits) / 1e6


@dataclass(frozen=True)
class MultiClassConfig:
    """Classes and scheduler for ``traffic_model = "multiclass"``.

    Scheduler: every class first gets up to ``capacity_share`` of the AP rate.
    With ``work_conserving`` capacity a class leaves unused is then offered to
    backlogged classes in ``priority`` order. Without it (the NESXR behaviour)
    unused capacity is wasted.
    """

    classes: tuple[ClassConfig, ...] = ()
    work_conserving: bool = True

    def __post_init__(self) -> None:
        names = [c.name for c in self.classes]
        if len(set(names)) != len(names):
            raise ValueError("class names must be unique")
        if sum(c.capacity_share for c in self.classes) > 1.0 + 1e-9:
            raise ValueError("class capacity shares must sum to <= 1")


@dataclass(frozen=True)
class LearningConfig:
    """Settings shared by the learning schemes (RL and FRL)."""

    reward: str = "qoe"  # "qoe", "rate" or "xr_throughput"
    fair_strategy: FairStrategy = FairStrategy.MINIMAX


@dataclass(frozen=True)
class AgentConfig:
    """Layer 1 (AP agents), layer 2 (coordination) and layer 3 (orchestrator) settings.

    Used by the agent schemes ``crl``, ``cfl`` and ``cfl_orch``.
    """

    learning_rate: float = 0.05  # SGD step for the per-action linear value model
    exploration_floor: float = 0.0  # epsilon never drops below this
    # reward each AP learns from: its own QoE, or the min QoE of its neighbourhood
    reward: str = "local"  # "local" or "neighbour_min"
    # ---- layer 2: federation
    fed_interval_steps: int = 50  # FedAvg every K steps (cfl, cfl_orch)
    bytes_per_param: int = 4  # float32 model parameters on the air
    # message kinds an AP may send; anything else is refused and logged
    allowed_messages: tuple[str, ...] = ("model_update", "qoe_summary", "link_intent")
    # ---- layer 2: link coordination (ccrl, ccrl_orch)
    # APs heard at or above this power coordinate their link choices every step
    coordination_rssi_dbm: float = -90.0
    link_intent_bytes: int = 2  # link bitmap + priority token per neighbour per step
    # traffic class that carries federation traffic ("" = account only, no airtime)
    fl_overhead_class: str = ""
    # ---- layer 3: rule-based orchestrator (cfl_orch)
    orchestrator_interval_steps: int = 100
    min_fed_interval_steps: int = 10
    max_fed_interval_steps: int = 500
    qoe_alarm_threshold: float = 0.5  # worst-user QoE below this triggers action
    exploration_boost: float = 0.3  # epsilon given to APs flagged by the orchestrator
    exploration_boost_steps: int = 50
    # ---- layer 3: QoS orchestrator (ccrl_orch)
    # reward class weights of layer 1 ({} = the traffic model's QoE weights);
    # layer 3 may change them with set_reward_weights
    reward_class_weights: dict[str, float] = field(default_factory=dict)
    # safety floor of the class-policy lever: every QoE class keeps this share
    min_realtime_share: float = 0.05
    # layer-2 rule: "proposal" drops links that a higher-priority coordination
    # neighbour proposed (uses only the messages sent); "grant" uses the links
    # already granted to higher-priority neighbours (needs their grants, which are
    # not messaged: kept for the ablation)
    coordination_rule: str = "proposal"
    # operator goal of the intent-aware layer 3 (see INTENTS); events may change it
    intent: str = "balanced"
    # fixed-policy baseline (qos_mode "static"): apply the rule table's policy for
    # this intent at every AP from the start and never change it ("" = only
    # throttle best effort)
    static_policy_intent: str = ""
    # or a custom fixed policy in the rule table's format
    # ({"shares": {...}, "priority": [...], "reward": {...} or None}); wins over static_policy_intent
    static_policy: dict = field(default_factory=dict)
    # "adaptive": protect APs while their QoE is low; "static": throttle the
    # best-effort classes at every AP from the start (the fixed-policy baseline)
    qos_mode: str = "adaptive"
    qos_alarm_qoe: float = 0.8  # an AP below this gets protection
    qos_restore_qoe: float = 0.95  # a protected AP above this gets its defaults back
    qoe_drop_alarm: float = 0.1  # a window-to-window QoE drop this large triggers re-exploration
    throttle_classes: tuple[str, ...] = ("bg",)  # best-effort classes layer 3 may throttle
    throttled_share: float = 0.0  # guaranteed share of a throttled class (work conserving: spare still flows)
    protect_priority_weight: float = 2.0  # coordination priority weight of protected APs
    max_priority_weight: float = 4.0
    # ---- layer 3: LLM orchestrator (cfl_llm)
    operator_intent: str = (
        "Maximise worst-user QoE across all APs. Keep digital-twin data fresh and "
        "AI requests within their deadlines. Keep federation overhead low when the "
        "network is healthy."
    )
    # "anthropic": the Claude API. "openai_compatible": any server with the
    # OpenAI chat-completions interface, e.g. a local Ollama or vLLM serving an
    # open model such as Qwen, or the OpenAI API itself (see docs/AGENTS.md)
    # "ollama": Ollama's own API (sets the context size and can turn thinking off;
    # the recommended way to run a local open model)
    llm_backend: str = "anthropic"
    llm_base_url: str = "http://localhost:11434/v1"  # Ollama's default address
    llm_num_ctx: int = 8192  # ollama backend: context window requested per call
    llm_think: bool = False  # ollama backend: let thinking models think first
    llm_timeout_s: float = 600.0  # a local model on CPU can be slow
    llm_model: str = "claude-opus-5-6"
    llm_effort: str = "medium"  # low | medium | high | xhigh | max
    llm_max_tokens: int = 4000
    # "cached": reuse a cached answer for an identical prompt, call the API otherwise
    # "replay": cache only, fail on a miss (exact, offline reproduction of a run)
    # "live":   always call the API (still records to the cache)
    llm_mode: str = "cached"
    llm_cache_path: str = "llm_cache.jsonl"

    def __post_init__(self) -> None:
        if self.llm_backend not in ("anthropic", "openai_compatible", "ollama"):
            raise ValueError("llm_backend must be 'anthropic', 'openai_compatible' or 'ollama'")
        if self.llm_mode not in ("cached", "replay", "live"):
            raise ValueError(f"unknown llm_mode {self.llm_mode!r}")
        if self.coordination_rule not in ("proposal", "grant"):
            raise ValueError("coordination_rule must be 'proposal' or 'grant'")
        if self.static_policy_intent and self.static_policy_intent not in INTENTS:
            raise ValueError(f"unknown static_policy_intent {self.static_policy_intent!r}")
        if self.intent not in INTENTS:
            raise ValueError(f"unknown intent {self.intent!r}; known: {sorted(INTENTS)}")
        if self.qos_mode not in ("adaptive", "static"):
            raise ValueError(f"unknown qos_mode {self.qos_mode!r}")
        if not 0.0 <= self.throttled_share <= 1.0:
            raise ValueError("throttled_share must be in [0, 1]")
        if not 1.0 <= self.protect_priority_weight <= self.max_priority_weight:
            raise ValueError("need 1 <= protect_priority_weight <= max_priority_weight")
        if self.reward not in ("local", "neighbour_min"):
            raise ValueError(f"unknown agent reward {self.reward!r}")
        if not (1 <= self.min_fed_interval_steps <= self.fed_interval_steps <= self.max_fed_interval_steps):
            raise ValueError("need 1 <= min_fed_interval <= fed_interval <= max_fed_interval")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


# Operator intents layer 3 understands. "text" is what the LLM orchestrator is
# told; "metric" is how the experiment scores the intent (see docs/AGENTS.md).
INTENTS: dict[str, dict[str, str]] = {
    "balanced": {"text": "Maximise the worst-user QoE across all APs, over all traffic classes.",
                 "metric": "worst-user combined QoE"},
    "xr": {"text": "XR is critical: maximise the worst-user XR QoE. Digital-twin, AI and "
                   "background traffic may get less as long as they keep working.",
           "metric": "worst-user XR QoE"},
    "dt": {"text": "Keep the digital-twin data fresh at every AP: minimise the worst-user "
                   "digital-twin age of information. XR and AI may get somewhat less.",
           "metric": "worst-user digital-twin AoI"},
    "ai": {"text": "AI-agent requests must meet their deadlines at every AP: minimise AI "
                   "deadline misses. Other classes may get somewhat less.",
           "metric": "AI deadline-miss ratio"},
    "bg_sla": {"text": "Maximise the worst-user QoE, but best-effort (background) users have a "
                       "service-level agreement: every AP must deliver at least 90% of its "
                       "background load.",
               "metric": "worst-user QoE with background delivery >= 90% at every AP"},
}


# How the experiment scores each intent: per-class weights of the operator's
# utility (classes not named weigh 0; "default" = the traffic model's weights).
# bg_sla is scored with the default weights plus the background-delivery check.
INTENT_UTILITY: dict[str, dict[str, float] | str] = {
    "balanced": "default",
    "xr": {"xr": 0.8, "dt": 0.1, "ai": 0.1},
    "dt": {"xr": 0.1, "dt": 0.8, "ai": 0.1},
    "ai": {"xr": 0.1, "dt": 0.1, "ai": 0.8},
    "bg_sla": "default",
}
BG_SLA_DELIVERY = 0.9


@dataclass(frozen=True)
class EventConfig:
    """A change during a realization, applied at the start of ``step``.

    Kinds (all random choices come from an event-only stream, so every scheme
    sees the same change):

    * ``traffic_scale``: from ``step`` on, the offered bits of class
      ``class_name`` are multiplied by ``factor`` at a *hotspot*: a random AP and
      its strongest-heard neighbours, ``ap_fraction`` of all APs (at least one).
    * ``foreign_aps``: ``count`` APs of a neighbouring, unmanaged network switch
      on at random positions. Each keeps a random non-empty link subset and
      transmits all the time. Managed agents cannot coordinate with them.
    * ``sta_move``: ``ap_fraction`` of the STAs move to a random point up to
      ``distance_m`` from their AP.
    * ``intent``: the operator's goal changes to ``intent`` (a key of ``INTENTS``);
      only an intent-aware layer 3 reacts to it.

    Realizations with events also report ``post_event_qoe``: QoE averaged over
    the steps from the first event on.
    """

    step: int
    kind: str = "traffic_scale"
    class_name: str = "bg"
    factor: float = 3.0
    ap_fraction: float = 0.25
    count: int = 4
    distance_m: float = 30.0
    intent: str = ""

    def __post_init__(self) -> None:
        if self.kind == "intent" and self.intent not in INTENTS:
            raise ValueError(f"unknown intent {self.intent!r}")
        if self.kind not in ("traffic_scale", "foreign_aps", "sta_move", "intent"):
            raise ValueError(f"unknown event kind {self.kind!r}")
        if self.step < 1 or self.factor < 0 or not 0 < self.ap_fraction <= 1:
            raise ValueError("event needs step >= 1, factor >= 0 and 0 < ap_fraction <= 1")
        if self.count < 1 or self.distance_m <= 0:
            raise ValueError("event needs count >= 1 and distance_m > 0")


@dataclass(frozen=True)
class SimConfig:
    num_aps: int = 16
    num_realizations: int = 500
    num_steps: int = 1000
    seed: int = 100
    radio: RadioConfig = field(default_factory=RadioConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    # "nesxr": the XR + background model of the NESXR 2026 paper (``traffic``).
    # "multiclass": the classes in ``multiclass`` (``traffic.step_duration_s`` is still the step).
    traffic_model: str = "nesxr"
    multiclass: MultiClassConfig = field(default_factory=MultiClassConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    events: tuple[EventConfig, ...] = ()  # scenario changes during a realization (multiclass only)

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
        if self.traffic_model not in ("nesxr", "multiclass"):
            raise ValueError(f"unknown traffic_model {self.traffic_model!r}")
        if self.traffic_model == "multiclass" and not self.multiclass.classes:
            raise ValueError("multiclass traffic needs at least one class")
        # events may be given as dicts (experiment files, --set)
        object.__setattr__(self, "events", tuple(e if isinstance(e, EventConfig) else EventConfig(**e) for e in self.events))
        if self.events and self.traffic_model != "multiclass":
            raise ValueError("events need traffic_model='multiclass'")
        for e in self.events:
            if e.kind == "traffic_scale" and e.class_name not in [c.name for c in self.multiclass.classes]:
                raise ValueError(f"event class {e.class_name!r} is not a traffic class")
        fl = self.agents.fl_overhead_class
        if fl and fl not in [c.name for c in self.multiclass.classes]:
            raise ValueError(f"fl_overhead_class {fl!r} is not a multiclass traffic class")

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
        mc_d = dict(data.pop("multiclass", {}))
        mc_d["classes"] = tuple(ClassConfig(**c) for c in mc_d.get("classes", ()))
        multiclass = MultiClassConfig(**mc_d)
        ag_d = dict(data.pop("agents", {}))
        for key in ("allowed_messages", "throttle_classes"):
            if key in ag_d:
                ag_d[key] = tuple(ag_d[key])
        agents = AgentConfig(**ag_d)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        data["events"] = tuple(e if isinstance(e, EventConfig) else EventConfig(**e) for e in data.get("events", ()))
        return cls(radio=radio, traffic=traffic, learning=learning, multiclass=multiclass, agents=agents, **data)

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


NESXR_RADIO = RadioConfig(interference_scaling="nesxr")


def nesxr26_config(**overrides: Any) -> SimConfig:
    """The configuration stated in the NESXR 2026 paper (Table 1), with its
    interference scaling."""
    base = SimConfig(radio=NESXR_RADIO)
    return base.with_overrides(**overrides) if overrides else base


def nesxr26_frl_log_config(**overrides: Any) -> SimConfig:
    """The traffic settings the NESXR 2026 FRL logs were actually produced with.

    ``run_frl.py`` looked up ``XR_ARRIVAL_BPS``/``R_STAR_BPS``/``BG_ARRIVAL_BPS``
    which did not exist in ``config.py`` and silently fell back to 8 Mbps XR,
    a 10 Mbps throughput target and no background traffic. Kept only so those
    logs can be reproduced and compared; do not use for new experiments.
    """
    base = SimConfig(radio=NESXR_RADIO).with_overrides(
        **{
            "traffic.xr_arrival_mbps": 8.0,
            "traffic.bg_arrival_mbps": 0.0,
            "traffic.xr_target_throughput_mbps": 10.0,
        }
    )
    return base.with_overrides(**overrides) if overrides else base


# ---- multi-class presets ------------------------------------------------------
#
# Digital-twin and AI numbers come from published sources where one exists. Each
# field below is tagged [source] or [assumption]; docs/TRAFFIC.md has the full
# references and the caveats. XR and background keep the NESXR 2026 loads.

XR_CLASS = ClassConfig(
    name="xr", arrival="constant", rate_mbps=30.0,
    capacity_share=0.5, priority=1,
    qoe="xr", qoe_weight=0.4, target_throughput_mbps=25.0, target_delay_s=0.020,
)

# Sensor rates of 3GPP TS 22.156 V19.1.0, Table 6.2-1, NOTE 2 [source]
DT_CAMERA_MBPS = 8.0
DT_LIDAR_MBPS = 35.0
DT_RADAR_MBPS = 0.160
DT_TELEMETRY_MBPS = 0.050  # the spec says "< 50 kbit/s"; the bound is used

# One twinned object with camera + radar + telemetry (8.21 Mbps).
_DT_PERIOD_S = 0.05  # [assumption] a value inside the 20-100 ms range of TS 22.156
DIGITAL_TWIN_CLASS = ClassConfig(
    name="dt", arrival="periodic", period_s=_DT_PERIOD_S,
    message_bits=(DT_CAMERA_MBPS + DT_RADAR_MBPS + DT_TELEMETRY_MBPS) * 1e6 * _DT_PERIOD_S,
    capacity_share=0.1, priority=0,  # [assumption] scheduler design
    deadline_s=0.01, drop_expired=False,  # [source] upper end of 1-10 ms, TR 22.870
    qoe="freshness", qoe_weight=0.3,  # [assumption] weight
    target_aoi_s=0.2,  # [source] 200 ms freshness bound, arXiv:2610.26201
)
# Stress variant: the same object with a LiDAR (43.21 Mbps), updated at the 10 Hz
# LiDAR sampling rate of TS 22.156 NOTE 3.
DIGITAL_TWIN_LIDAR_CLASS = replace(
    DIGITAL_TWIN_CLASS, period_s=0.1,
    message_bits=(DT_CAMERA_MBPS + DT_LIDAR_MBPS + DT_RADAR_MBPS + DT_TELEMETRY_MBPS) * 1e6 * 0.1,
)

# LLM-agent requests: every call re-sends the accumulated context (arXiv:2612.15561).
AI_CLASS = ClassConfig(
    name="ai", arrival="lognormal",
    num_sources=20,  # [assumption] user count borrowed from the classroom case, arXiv:2610.07900
    iat_median_s=15.319, iat_sigma=1.315,  # [source] pooled log-normal fit
    message_bits=121e3 * 8,  # [source] median request, 121 KB
    message_sigma=0.1466,  # [source] derived: ln(p90/p50)/1.2816 with p90 = 146 KB
    capacity_share=0.2, priority=2,  # [assumption] scheduler design
    deadline_s=0.1,  # [assumption] no published radio-side deadline was found
    qoe="deadline", qoe_weight=0.3,  # [assumption] weight
)
BACKGROUND_CLASS = ClassConfig(
    name="bg", arrival="constant", rate_mbps=10.0,
    capacity_share=0.2, priority=3,
    qoe="none",
)


def multiclass_config(**overrides: Any) -> SimConfig:
    """XR + digital twin + AI service + background, work-conserving scheduler.

    Digital-twin and AI values are tagged source/assumption above; see docs/TRAFFIC.md.
    """
    base = SimConfig(
        traffic_model="multiclass",
        multiclass=MultiClassConfig(
            classes=(XR_CLASS, DIGITAL_TWIN_CLASS, AI_CLASS, BACKGROUND_CLASS),
            work_conserving=True,
        ),
    )
    return base.with_overrides(**overrides) if overrides else base


FL_OVERHEAD_CLASS = ClassConfig(
    name="fl", arrival="constant", rate_mbps=0.0,  # filled by federation rounds
    capacity_share=0.0, priority=0, qoe="none", is_overhead=True,
)


def multiclass_fl_config(**overrides: Any) -> SimConfig:
    """``multiclass_config()`` plus an ``fl`` class that carries the model
    updates of federated agents, so federation costs airtime."""
    base = multiclass_config()
    base = base.with_overrides(
        multiclass=replace(base.multiclass, classes=base.multiclass.classes + (FL_OVERHEAD_CLASS,)),
        **{"agents.fl_overhead_class": "fl"},
    )
    return base.with_overrides(**overrides) if overrides else base


def multiclass_fl_lidar_config(**overrides: Any) -> SimConfig:
    """``multiclass_fl_config()`` with the LiDAR digital twin: a heavy-load stress case."""
    base = multiclass_fl_config()
    classes = tuple(DIGITAL_TWIN_LIDAR_CLASS if c.name == "dt" else c for c in base.multiclass.classes)
    base = base.with_overrides(multiclass=replace(base.multiclass, classes=classes))
    return base.with_overrides(**overrides) if overrides else base


# The illustrative digital-twin and AI numbers used before published sources were
# adopted. Kept only to reproduce the paper_v1 sweep; not for new experiments.
_PLACEHOLDER_CLASSES = {
    "dt": ClassConfig(
        name="dt", arrival="periodic", message_bits=40e3, period_s=0.05,
        event_rate_per_s=2.0, event_bits=400e3,
        capacity_share=0.1, priority=0, deadline_s=0.05, drop_expired=False,
        qoe="freshness", qoe_weight=0.3, target_aoi_s=0.1,
    ),
    "ai": ClassConfig(
        name="ai", arrival="poisson", rate_per_s=5.0, message_bits=2e6,
        capacity_share=0.2, priority=2, deadline_s=0.1,
        qoe="deadline", qoe_weight=0.3,
    ),
}


def multiclass_fl_placeholder_config(**overrides: Any) -> SimConfig:
    """``multiclass_fl_config()`` with the old placeholder dt/ai numbers (paper_v1)."""
    base = multiclass_fl_config()
    classes = tuple(_PLACEHOLDER_CLASSES.get(c.name, c) for c in base.multiclass.classes)
    base = base.with_overrides(multiclass=replace(base.multiclass, classes=classes))
    return base.with_overrides(**overrides) if overrides else base


def nesxr_as_multiclass_config(**overrides: Any) -> SimConfig:
    """The NESXR 2026 XR + background model expressed as two classes.

    Gives the same XR throughput and QoE as ``traffic_model="nesxr"``; used to
    check the multi-class engine against the published model.
    """
    t = TrafficConfig()
    base = SimConfig(
        radio=NESXR_RADIO,
        traffic_model="multiclass",
        multiclass=MultiClassConfig(
            classes=(
                ClassConfig(
                    name="xr", arrival="constant", rate_mbps=t.xr_arrival_mbps,
                    capacity_share=t.xr_capacity_share, priority=0,
                    qoe="xr", qoe_weight=1.0,
                    target_throughput_mbps=t.xr_target_throughput_mbps,
                    target_delay_s=t.xr_target_delay_s,
                    qoe_throughput_weight=t.qoe_throughput_weight,
                    qoe_delay_weight=t.qoe_delay_weight,
                    delay_metric="proxy", delay_cap_s=t.xr_delay_cap_s,
                ),
                ClassConfig(
                    name="bg", arrival="constant", rate_mbps=t.bg_arrival_mbps,
                    capacity_share=t.bg_capacity_share, priority=1, qoe="none",
                ),
            ),
            work_conserving=False,
        ),
    )
    return base.with_overrides(**overrides) if overrides else base
