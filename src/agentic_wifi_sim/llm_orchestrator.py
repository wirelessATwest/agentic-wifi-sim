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
- set_class_policy (aps, priority, class_values): the traffic policy of the
  listed APs. class_values sets each named class's guaranteed capacity share
  (classes not named go back to their default share); priority lists classes in
  the order spare capacity is handed out (classes not listed follow in their
  default order; an empty list restores the default order). Shares must add up
  to at most 1, and every class with a QoE keeps at least the stated minimum.
- set_reward_weights (class_values): the per-class weights (0 to 1) of the QoE
  that layer-1 agents learn from, at every AP. Classes not named weigh 0.

Directives outside the stated bounds are rejected. Issue no directive when the
network is fine: every change has a cost. Base each decision on the report and
the operator intent, and explain it briefly in `analysis`, including any
anomaly you notice and its likely cause. The operator intent can change during
the run; the report says when it did.
"""

FEDERATED_KINDS = ["set_fed_interval", "boost_exploration", "set_reward"]
QOS_KINDS = ["set_class_share", "set_priority", "boost_exploration", "set_reward",
             "set_class_policy", "set_reward_weights"]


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
                        "priority": {"type": "array", "items": {"type": "string"}},
                        "class_values": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"class_name": {"type": "string"}, "value": {"type": "number"}},
                                "required": ["class_name", "value"],
                                "additionalProperties": False,
                            },
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["kind", "int_value", "aps", "text_value", "class_name", "share", "weight",
                                 "priority", "class_values", "reason"],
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


def openai_compatible_payload(request: dict[str, Any]) -> dict[str, Any]:
    """The same request in the OpenAI chat-completions format."""
    schema = request["output_config"]["format"]["schema"]
    return {
        "model": request["model"],
        "messages": [{"role": "system", "content": request["system"]}, *request["messages"]],
        "max_tokens": request["max_tokens"],
        "temperature": 0,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "orchestrator_decision", "strict": True, "schema": schema}},
    }


def ollama_payload(request: dict[str, Any], num_ctx: int, think: bool) -> dict[str, Any]:
    """The same request for Ollama's own /api/chat: JSON-schema output, a fixed
    context size (so the ~2k-token prompt is never cut) and thinking off."""
    return {
        "model": request["model"],
        "messages": [{"role": "system", "content": request["system"]}, *request["messages"]],
        "stream": False,
        "format": request["output_config"]["format"]["schema"],
        "think": think,
        "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": request["max_tokens"]},
    }


def ollama_complete(request: dict[str, Any], base_url: str, timeout_s: float, num_ctx: int, think: bool) -> str:
    """Call a local Ollama through its own API (standard library only)."""
    import urllib.error
    import urllib.request

    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    payload = ollama_payload(request, num_ctx, think)

    def post(p: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(root + "/api/chat", data=json.dumps(p).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode())

    try:
        try:
            body = post(payload)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 400 and "think" in detail.lower():  # a model without a thinking switch
                payload.pop("think")
                body = post(payload)
            else:
                raise urllib.error.HTTPError(e.url, e.code, detail, e.headers, None) from e
    except urllib.error.HTTPError as e:
        detail = str(e.msg)[:300]
        raise RuntimeError(f"Ollama refused the request ({e.code}): {detail}. Is the model pulled "
                           f"('ollama pull {request['model']}')?") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise RuntimeError(f"Ollama at {root} did not answer ({e}). Is the Ollama app running? A slow model "
                           "may need a larger agents.llm_timeout_s, or --workers 1 so requests do not queue.") from e
    if body.get("done_reason") == "length":
        raise RuntimeError("LLM orchestrator response hit max_tokens; raise agents.llm_max_tokens")
    if body.get("prompt_eval_count") and body["prompt_eval_count"] >= num_ctx:
        raise RuntimeError(f"The prompt filled the whole {num_ctx}-token context and may have been cut; "
                           "raise agents.llm_num_ctx")
    return (body.get("message") or {}).get("content") or ""


def openai_compatible_complete(request: dict[str, Any], base_url: str, timeout_s: float) -> str:
    """Call an OpenAI-compatible chat-completions server (tested design: a local Ollama).

    With Ollama, set OLLAMA_CONTEXT_LENGTH=8192 before starting it: the prompt is
    about 2k tokens and Ollama's default context can be smaller. Newer OpenAI
    reasoning models may reject ``max_tokens``/``temperature``; untested.

    Uses only the standard library. The key, if the server needs one, is read
    from ``OPENAI_API_KEY``; a local Ollama needs none.
    """
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(openai_compatible_payload(request)).encode(),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise RuntimeError(f"LLM server at {base_url} did not answer ({e}). Is it running? "
                           "For Ollama: start the Ollama app, then 'ollama pull <model>'. A slow model "
                           "may need a larger agents.llm_timeout_s, or --workers 1 so requests do not queue.") from e
    choice = body["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("LLM orchestrator response hit max_tokens; raise agents.llm_max_tokens")
    return choice["message"].get("content") or ""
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
        if COMPLETE_FN is not None:
            self.complete = COMPLETE_FN
        elif a.llm_backend == "ollama":
            self.complete = lambda req: ollama_complete(req, a.llm_base_url, a.llm_timeout_s, a.llm_num_ctx,
                                                        a.llm_think)
        elif a.llm_backend == "openai_compatible":
            self.complete = lambda req: openai_compatible_complete(req, a.llm_base_url, a.llm_timeout_s)
        else:
            self.complete = anthropic_complete
        self.intent = a.intent
        self.intent_changed_at: int | None = None
        # with the QoS levers the LLM sets the first policy at step 1, as the rule table does
        self._intent_pending = self.qos
        self._served0 = self._arrived0 = None

    def set_intent(self, intent: str) -> None:
        if intent != self.intent:
            self.intent, self._intent_pending = intent, True

    def intent_text(self) -> str:
        """The operator intent the LLM is given: the intent's text, else the free-form one."""
        from .config import INTENTS

        if self.cfg.agents.intent != "balanced" or self.intent_changed_at is not None:
            return INTENTS[self.intent]["text"]
        return self.cfg.agents.operator_intent

    # ------------------------------------------------------------------
    def observe(self, t: int, obs: Observation) -> None:
        a = self.cfg.agents
        self.window.append(obs.qoe.copy())
        for key, val in obs.extra.items():
            if key.endswith("_qoe"):
                self.class_window.setdefault(key, []).append(np.asarray(val).copy())
        if self._intent_pending:  # start, or a new goal: decide now, not at the next report
            self._intent_pending = False
            if t > 1:
                self.intent_changed_at = t
        elif t % a.orchestrator_interval_steps:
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
            **self.class_state(),
            "priority_weights": [round(float(w), 2) for w in self.scheme.priority_weight],
            "max_priority_weight": a.max_priority_weight,
            "reward_mode": self.scheme.reward_mode,
            "aps_with_boosted_exploration": [int(i) for i in np.flatnonzero(self.scheme.eps_boost > 0)],
            "recent_history": self.history[-3:],
        }

    def class_state(self) -> dict[str, Any]:
        """Traffic classes, their current policy and delivery since the last report."""
        tr = self.scheme.traffic
        if tr is None or not hasattr(tr, "order"):
            return {}
        a = self.cfg.agents
        names = [c.name for c in tr.classes]
        served, arrived = tr.served.copy(), tr.arrived.copy()
        if self._served0 is None:
            ds, da = served, arrived
        else:
            ds, da = served - self._served0, arrived - self._arrived0
        self._served0, self._arrived0 = served, arrived
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(da > 0, ds / np.maximum(da, 1e-12), 1.0)
        orders = [" > ".join(names[c] for c in tr.order[:, i]) for i in range(tr.n)]
        common = max(set(orders), key=orders.count)
        return {
            "operator_intent_changed_at_step": self.intent_changed_at,
            "classes": {
                c.name: {
                    "qoe": c.qoe, "default_share": c.capacity_share,
                    "share_per_ap": [round(float(x), 3) for x in tr.share[tr.class_index[c.name]]],
                    "worst_ap_delivered_fraction": round(float(ratio[tr.class_index[c.name]].min()), 3),
                    "aps_below_90pct_delivered": [int(i) for i in np.flatnonzero(ratio[tr.class_index[c.name]] < 0.9)],
                } for c in tr.classes
            },
            "scheduling_order": {"most_aps": common,
                                 "other_aps": {str(i): o for i, o in enumerate(orders) if o != common}},
            "reward_weights": self.scheme.reward_w or "default (traffic model QoE weights)",
            "min_qoe_class_share": a.min_realtime_share,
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
                "content": (f"Operator intent: {self.intent_text() if self.qos else a.operator_intent}\n\n"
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
        elif kind == "set_class_policy":
            value = {"aps": list(item.get("aps", [])), "priority": list(item.get("priority", [])),
                     "shares": {str(cv.get("class_name")): cv.get("value") for cv in item.get("class_values", [])}}
        elif kind == "set_reward_weights":
            value = {"weights": {str(cv.get("class_name")): cv.get("value") for cv in item.get("class_values", [])}}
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
