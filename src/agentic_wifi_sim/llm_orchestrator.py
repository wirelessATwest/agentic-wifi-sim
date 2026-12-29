"""Layer 3 LLM orchestrator.

Every ``orchestrator_interval_steps`` the orchestrator:

1. builds a compact JSON **network report** from layer-1/2 summaries: per-AP QoE
   of the last window, per-class QoE, the worst APs, the current federation
   interval and reward mode, and the effect of its previous directives;
2. asks Claude, together with the operator's natural-language **intent**
   (``agents.operator_intent``), for an analysis and a list of directives,
   constrained to a JSON schema (structured outputs);
3. passes every directive through the same :class:`DirectiveValidator` as the
   rule-based orchestrator, and applies only those that pass.

The LLM never touches per-step radio control. It only chooses among the
approved directive types: ``set_fed_interval``, ``boost_exploration`` and
``set_reward`` for ``cfl_llm``; ``set_class_share``, ``set_priority``,
``boost_exploration`` and ``set_reward`` for ``ccrl_llm`` (link coordination at
layer 2, the same levers as the rule-based QoS orchestrator).

Reproducibility: answers are stored in a JSONL cache keyed by a hash of the
model and the full request. ``llm_mode="replay"`` re-runs an experiment exactly,
offline. ``"cached"`` only calls the API for prompts it has not seen.

Needs the ``anthropic`` package (``pip install -e ".[llm]"``) and credentials
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile), except in replay mode.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .agents import Directive, Orchestrator
from .config import SimConfig
from .schemes import Observation

SYSTEM_PROMPT = """\
You are the layer-3 orchestrator of a simulated dense multi-AP Wi-Fi network.
Each AP runs a fast learning agent (layer 1) that picks which Wi-Fi links to
use every 10 ms. Neighbouring APs periodically average their model parameters
(layer 2, federated learning). You do not control links directly. Every few
hundred milliseconds you receive a network report and may issue directives
that change how layers 1 and 2 behave:

- set_fed_interval (int_value): steps between federated averaging rounds.
  Shorter coordinates neighbours more but costs airtime.
- boost_exploration (aps): temporarily raise exploration for the listed APs so
  they reconsider their link policy. At most half of the APs at once.
- set_reward (text_value "local" or "neighbour_min"): whether each AP learns
  from its own QoE or from the worst QoE in its interference neighbourhood.

Directives outside the stated bounds are rejected. Issue no directive when the
network is fine: every change has a cost. Base each decision on the report, and
explain it briefly in `analysis`, including any anomaly you notice and its
likely cause.
"""

QOS_SYSTEM_PROMPT = """\
You are the layer-3 orchestrator of a simulated dense multi-AP Wi-Fi network.
Each AP runs a fast learning agent (layer 1) that picks which Wi-Fi links to
use every 10 ms. Every step, APs that hear each other exchange their intended
links and resolve conflicts in a shared random priority order (layer 2, link
coordination). You do not control links directly. Every second of simulated
time you receive a network report and may issue directives that change how
layers 1 and 2 behave:

- set_class_share (aps, class_name, share): set the guaranteed capacity share
  of a best-effort class at the listed APs. share must be between 0 and the
  class default; share -1 restores the default. The scheduler is work
  conserving, so a throttled class still gets capacity others leave unused.
- set_priority (aps, weight): coordination priority weight of the listed APs,
  1 (default) to the stated maximum. Higher weight makes an AP more likely to
  choose its links before its neighbours. At most half of the APs above 1.
- boost_exploration (aps): temporarily raise exploration for the listed APs so
  they reconsider their link policy. At most half of the APs at once.
- set_reward (text_value "local" or "neighbour_min"): whether each AP learns
  from its own QoE or from the worst QoE in its interference neighbourhood.

Directives outside the stated bounds are rejected. Issue no directive when the
network is fine: every change has a cost. Base each decision on the report and
the operator intent, and explain it briefly in `analysis`, including any
anomaly you notice and its likely cause.
"""

FEDERATED_KINDS = ["set_fed_interval", "boost_exploration", "set_reward"]
QOS_KINDS = ["set_class_share", "set_priority", "boost_exploration", "set_reward"]


def response_schema(kinds: list[str]) -> dict[str, Any]:
    """JSON schema of an answer: an analysis and directives of the given kinds.

    Every field is required (structured outputs); fields a kind does not use
    are ignored.
    """
    return {
        "type": "object",
        "properties": {
            "analysis": {"type": "string"},
            "directives": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": list(kinds)},
                        "int_value": {"type": "integer"},
                        "aps": {"type": "array", "items": {"type": "integer"}},
                        "text_value": {"type": "string"},
                        "class_name": {"type": "string"},
                        "share": {"type": "number"},
                        "weight": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                    "required": ["kind", "int_value", "aps", "text_value", "class_name", "share", "weight", "reason"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["analysis", "directives"],
        "additionalProperties": False,
    }


RESPONSE_SCHEMA = response_schema(FEDERATED_KINDS)
QOS_RESPONSE_SCHEMA = response_schema(QOS_KINDS)

# A completion function takes the request dict and returns the response text.
CompleteFn = Callable[[dict[str, Any]], str]


def anthropic_complete(request: dict[str, Any]) -> str:
    """Call the Claude Messages API with structured outputs."""
    import anthropic

    client = anthropic.Anthropic()
    for _ in range(2):  # an answer that never matched the schema can succeed when resent
        response = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **request,
        )
        if response.stop_reason != "schema_enforcement_failed":
            break
    else:
        return ""  # counted as a bad response; no directive is applied
    if response.stop_reason == "refusal":
        raise RuntimeError(f"LLM orchestrator request refused: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("LLM orchestrator response hit max_tokens; raise agents.llm_max_tokens")
    return next(b.text for b in response.content if b.type == "text")


class LLMCache:
    """Append-only JSONL cache: {"key", "request", "response"} per line."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.entries: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    self.entries[e["key"]] = e["response"]

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        blob = json.dumps(request, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, request: dict[str, Any]) -> str | None:
        return self.entries.get(self.key(request))

    def put(self, request: dict[str, Any], response: str) -> None:
        k = self.key(request)
        self.entries[k] = response
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": k, "request": request, "response": response}) + "\n")


# Test hook: replace to inject a fake model. None means the real API.
COMPLETE_FN: CompleteFn | None = None
_CACHES: dict[str, LLMCache] = {}


def _cache_for(path: str) -> LLMCache:
    if path not in _CACHES:
        _CACHES[path] = LLMCache(path)
    return _CACHES[path]


class LLMOrchestrator(Orchestrator):
    def __init__(self, cfg: SimConfig, scheme) -> None:
        super().__init__(cfg, scheme)
        a = cfg.agents
        self.window: list[np.ndarray] = []
        self.class_window: dict[str, list[np.ndarray]] = {}
        self.history: list[dict[str, Any]] = []  # previous reports + decisions
        self.analyses: list[str] = []
        self.calls = 0
        self.cache_hits = 0
        self.failures = 0
        self.cache = _cache_for(a.llm_cache_path)
        self.complete = COMPLETE_FN or anthropic_complete

    # ------------------------------------------------------------------
    def observe(self, t: int, obs: Observation) -> None:
        a = self.cfg.agents
        self.window.append(obs.qoe.copy())
        for key, val in obs.extra.items():
            if key.endswith("_qoe"):
                self.class_window.setdefault(key, []).append(np.asarray(val).copy())
        if t % a.orchestrator_interval_steps:
            return
        report = self.report(t)
        self.window, self.class_window = [], {}
        decision = self.decide(report)
        if decision is None:
            return
        self.analyses.append(decision.get("analysis", ""))
        outcomes = []
        for item in decision.get("directives", []):
            d = self.to_directive(t, item)
            ok = self.apply(d)
            outcomes.append({"kind": d.kind, "value": _jsonable(d.value), "applied": ok,
                             "rejected_because": "" if ok else self.rejected[-1][1]})
        self.history.append({"step": t, "worst_qoe": report["worst_qoe"],
                             "mean_qoe": report["mean_qoe"], "directives": outcomes})

    @property
    def qos(self) -> bool:
        return bool(getattr(self.scheme, "coordinated", False))

    def report(self, t: int) -> dict[str, Any]:
        q = np.mean(self.window, axis=0)
        worst = np.argsort(q)[: min(4, len(q))]
        if self.qos:
            return self.qos_report(t, q, worst)
        return {
            "step": t,
            "time_s": round(t * self.cfg.traffic.step_duration_s, 3),
            "num_aps": int(len(q)),
            "mean_qoe": round(float(q.mean()), 3),
            "worst_qoe": round(float(q.min()), 3),
            "per_ap_qoe": [round(float(x), 3) for x in q],
            "worst_aps": [int(i) for i in worst],
            "per_class_mean_qoe": {
                k[: -len("_qoe")]: round(float(np.mean(v)), 3) for k, v in sorted(self.class_window.items())
            },
            "fed_interval_steps": int(self.scheme.fed_interval),
            "fed_interval_bounds": [self.cfg.agents.min_fed_interval_steps, self.cfg.agents.max_fed_interval_steps],
            "reward_mode": self.scheme.reward_mode,
            "aps_with_boosted_exploration": [int(i) for i in np.flatnonzero(self.scheme.eps_boost > 0)],
            "recent_history": self.history[-3:],
        }

    def qos_report(self, t: int, q: np.ndarray, worst: np.ndarray) -> dict[str, Any]:
        a = self.cfg.agents
        tr = self.scheme.traffic
        shares: dict[str, Any] = {}
        if tr is not None and hasattr(tr, "share"):
            for cls in a.throttle_classes:
                c = tr.class_index[cls]
                shares[cls] = {"default": round(float(tr.shares[c]), 3),
                               "per_ap": [round(float(x), 3) for x in tr.share[c]]}
        return {
            "step": t,
            "time_s": round(t * self.cfg.traffic.step_duration_s, 3),
            "num_aps": int(len(q)),
            "mean_qoe": round(float(q.mean()), 3),
            "worst_qoe": round(float(q.min()), 3),
            "per_ap_qoe": [round(float(x), 3) for x in q],
            "worst_aps": [int(i) for i in worst],
            "per_class_mean_qoe": {
                k[: -len("_qoe")]: round(float(np.mean(v)), 3) for k, v in sorted(self.class_window.items())
            },
            "per_class_worst_ap_qoe": {
                k[: -len("_qoe")]: round(float(np.mean(v, axis=0).min()), 3) for k, v in sorted(self.class_window.items())
            },
            "best_effort_shares": shares,
            "priority_weights": [round(float(w), 2) for w in self.scheme.priority_weight],
            "max_priority_weight": a.max_priority_weight,
            "reward_mode": self.scheme.reward_mode,
            "aps_with_boosted_exploration": [int(i) for i in np.flatnonzero(self.scheme.eps_boost > 0)],
            "recent_history": self.history[-3:],
        }

    def request(self, report: dict[str, Any]) -> dict[str, Any]:
        a = self.cfg.agents
        system, schema = (QOS_SYSTEM_PROMPT, QOS_RESPONSE_SCHEMA) if self.qos else (SYSTEM_PROMPT, RESPONSE_SCHEMA)
        return {
            "model": a.llm_model,
            "max_tokens": a.llm_max_tokens,
            "system": system,
            "output_config": {"effort": a.llm_effort,
                              "format": {"type": "json_schema", "schema": schema}},
            "messages": [{
                "role": "user",
                "content": (f"Operator intent: {a.operator_intent}\n\n"
                            f"Network report (JSON):\n{json.dumps(report, sort_keys=True)}"),
            }],
        }

    def decide(self, report: dict[str, Any]) -> dict[str, Any] | None:
        a = self.cfg.agents
        req = self.request(report)
        text = None if a.llm_mode == "live" else self.cache.get(req)
        if text is not None:
            self.cache_hits += 1
        else:
            if a.llm_mode == "replay":
                raise RuntimeError("llm_mode='replay' but this prompt is not in the cache "
                                   f"({a.llm_cache_path})")
            text = self.complete(req)
            self.calls += 1
            self.cache.put(req, text)
        try:
            decision = json.loads(text)
            if not isinstance(decision.get("directives"), list):
                raise ValueError("directives is not a list")
            return decision
        except (json.JSONDecodeError, ValueError, AttributeError):
            self.failures += 1
            return None

    @staticmethod
    def to_directive(t: int, item: dict[str, Any]) -> Directive:
        kind = str(item.get("kind", ""))
        if kind == "set_fed_interval":
            value: Any = item.get("int_value")
        elif kind == "boost_exploration":
            value = list(item.get("aps", []))
        elif kind == "set_class_share":
            share = item.get("share")
            value = {"aps": list(item.get("aps", [])), "class": item.get("class_name"),
                     "share": None if share is not None and float(share) < 0 else share}
        elif kind == "set_priority":
            value = {"aps": list(item.get("aps", [])), "weight": item.get("weight")}
        else:
            value = item.get("text_value")
        return Directive(t, kind, value, str(item.get("reason", "")))

    def audit(self) -> dict[str, float]:
        out = super().audit()
        out.update({
            "llm_calls": float(self.calls),
            "llm_cache_hits": float(self.cache_hits),
            "llm_bad_responses": float(self.failures),
        })
        return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v
