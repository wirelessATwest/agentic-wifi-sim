# Agents: layers 1–3

Three schemes put the layered architecture from [ROADMAP.md](ROADMAP.md) into
practice. They run with either traffic model, but are meant for the multi-class
one (`--preset multiclass_fl`, which adds an `fl` class that carries
model updates over the air).

| Scheme | L1 AP agent | L2 coordination | L3 orchestrator |
|---|---|---|---|
| `crl` | contextual bandit on local state | none | none |
| `cfl` | contextual bandit | FedAvg of model parameters with neighbours | none |
| `cfl_orch` | contextual bandit | FedAvg | rule-based |
| `ccrl` | contextual bandit | link coordination | none |
| `ccrl_orch` | contextual bandit | link coordination | QoS orchestrator |

For comparison: `rl` is a context-free bandit, and `frl` (FeMLA) shares scalar
QoE metrics, not parameters.

## Layer 1: traffic-aware AP agent

- **State** (its own observation only): combined QoE, each class's QoE, XR delay,
  rate / interference-free rate, share of APs sharing a link. Plus a bias term.
- **Model:** one linear value function per link action, `Q(s, a) = w_a · x(s)`.
  It is updated by SGD on the observed reward (`agents.learning_rate`).
- **Action:** epsilon-greedy, `eps = max(1/sqrt(t), exploration_floor)`. The
  orchestrator can temporarily raise eps for chosen APs.
- **Reward** (`agents.reward`): `local` (own QoE) or `neighbour_min` (min QoE over
  the neighbourhood, from `qoe_summary` messages: FeMLA's max-min idea).

## Layer 2: coordination

- **Message bus** (`coordination.py`): the only way information leaves an AP.
  It delivers only the message kinds in `agents.allowed_messages`, and only to
  interference neighbours. Every message is logged: step, sender, receiver,
  kind, bytes, delivered or refused. The default policy allows `model_update` and
  `qoe_summary`. Anything else, such as raw traces, is refused.
- **FedAvg:** every `agents.fed_interval_steps`, each AP sends its parameters
  (`actions x features x bytes_per_param`) to its neighbours. Then it replaces its
  model with the sample-weighted average of its own and the ones it received. This
  is parameter-based federated learning over a neighbourhood graph. There is no
  central server.
- **Overhead:** with `agents.fl_overhead_class = "fl"` the update bits are put
  in that traffic class, so federation competes for airtime. Only federated
  schemes generate them.
- **Audit output** per realization: `messages_delivered`, `messages_refused`,
  `bytes_<kind>`, `fed_rounds`, plus `mean_*` of each in `summary.csv`.

Privacy here means *data minimisation by policy*. Model updates can still leak
information. There is no secure aggregation or differential privacy yet, so
don't claim formal privacy.

### Why FedAvg does not help here

With 2 links, neighbouring APs do best when they pick *different* links: it is
an anti-coordination problem. FedAvg pulls neighbours' value models towards the
same preferences, so it cannot help and the federation interval (the old L3
lever) does not matter. In the 2–16 AP sweeps (`experiments/paper_v1.json`)
`cfl` adds +0.01 ± 0.01 worst-user QoE over `crl` at 16 APs.

## Layer 2: link coordination (`ccrl`)

Every step, after layer 1 proposes links:

1. Each AP sends its proposal (`link_intent`, `agents.link_intent_bytes` per
   neighbour) to its **coordination neighbours**: the APs whose beacons it hears at
   or above `agents.coordination_rssi_dbm` (default -90 dBm, wider than the
   -82 dBm interference graph used for FRL and the neighbour-min reward).
2. All APs draw the same random priority order (a weighted random permutation,
   weights from layer 3, all 1 by default), so the order is fair over time.
3. Each AP keeps the proposed links that no higher-priority coordination
   neighbour proposed. If none is left, it keeps the link the fewest of them
   proposed. Every AP decides alone from the proposals it received and the
   shared order, so the proposals are the only messages
   (`agents.coordination_rule = "proposal"`, the default).

`coordination_rule = "grant"` instead goes through the order and compares with
the links already *granted* to higher-priority neighbours. That is conflict-free
but needs those grants, which are not messaged, so it is kept only for the
ablation (`paper_v2*.json` used it).

Layer 1 learns from the links actually used. The bytes go through the message
bus (audit `bytes_link_intent`) and, with `fl_overhead_class`, into the
overhead traffic class. If the policy does not allow `link_intent`, `ccrl` is
exactly `crl`. The abstraction is one coordination round per step, as a
multi-AP coordination exchange would provide. It does not model the latency of
that exchange.

Ordering by QoE (worst AP first, every step) was tried and did worse than the
fair random order: it locks the same APs out of their links.

## Layer 3: QoS orchestrator (`ccrl_orch`)

Every `orchestrator_interval_steps`, from each AP's mean QoE over the window:

- **protect** APs below `qos_alarm_qoe` (default 0.8, at most half the APs):
  `set_class_share` lowers the guaranteed share of the `throttle_classes`
  (default `bg`) to `throttled_share` there (the scheduler is work conserving,
  so best effort still gets spare capacity), and `set_priority` raises their
  coordination weight to `protect_priority_weight`;
- **re-explore** at APs whose QoE dropped by `qoe_drop_alarm` or more;
- **release** protected APs once they are above `qos_restore_qoe`.

The validator only lets layer 3 *lower* a best-effort share (never raise one,
never touch XR, DT or AI), bounds the priority weight by `max_priority_weight`
and prioritises at most half the APs.

`agents.qos_mode = "static"` is the **fixed-policy baseline**: best effort loses
its guaranteed share at every AP from the start, and nothing else changes.

### Results on the corrected model (`paper_v3*.json`)

Standard SINR, proposal rule, 100x100 m, 500 realizations, paired over realizations.

- `paper_v3.json`, 16 APs, worst-user QoE: FRL 0.756, FRL / CRL on the wider
  graph 0.742 / 0.732, `ccrl` 0.797, fixed policy 0.815, `ccrl_orch` 0.830.
  `ccrl` − FRL +0.041 ± 0.014, − `frl_t90` +0.055 ± 0.015; `ccrl_orch` − fixed
  policy +0.015 ± 0.002. Outage 1.7 % (FRL) → 0; worst DT AoI 432 → 58 ms.
  At 8 APs FRL is better on worst-user QoE (0.966 vs 0.947); layer 2 helps
  only when the network is dense.
- `paper_v3_dynamic.json`, 16 APs: FRL 0.345, CRL wider graph 0.411, `ccrl`
  0.479, fixed policy 0.509, `ccrl_orch` 0.512 (`ccrl` − FRL +0.134 ± 0.008;
  `ccrl_orch` − fixed policy +0.003 ± 0.003).
- `paper_v3_sensitivity.json` (200 realizations): at 200x200 m nothing is left
  to gain (`ccrl` − FRL −0.004 ± 0.010); at 100x100 m the proposal rule beats the
  grant rule by +0.052 ± 0.017.

### Earlier results on the NESXR scaling (`paper_v2*.json`, grant rule, 200x200 m)

`experiments/paper_v2.json`, worst-user QoE: FRL 0.58, CRL (neighbour-min) 0.65,
FRL / CRL on the wider graph 0.74 / 0.73, `ccrl` 0.81, `ccrl` + fixed policy 0.83,
`ccrl_orch` 0.84. `ccrl` vs CRL +0.16 ± 0.02, vs the wider-graph baselines
+0.07 ± 0.01; `ccrl_orch` vs `ccrl` +0.028 ± 0.005, vs the fixed policy +0.006 ± 0.003.

`experiments/paper_v2_dynamic.json` (half the users move at step 300, six foreign
APs switch on at step 600): FRL 0.32, CRL 0.40, `ccrl` 0.45, fixed policy 0.47,
`ccrl_orch` 0.46 (`ccrl` vs CRL +0.05 ± 0.01; `ccrl_orch` vs fixed policy
-0.007 ± 0.004).

### Design-phase ablations (placeholder traffic, 16 APs, paired over realizations)

- `ccrl` vs `crl` with neighbour-min reward: worst-user QoE 0.74 vs 0.49. Even
  when FRL and CRL get the same wider neighbour graph (0.59, 0.61), `ccrl` adds
  +0.14 ± 0.03.
- `ccrl_orch` vs `ccrl`: +0.04 ± 0.01, digital-twin worst AoI 300 → 166 ms.
  Most of it is the best-effort throttling, and the fixed policy gets the same
  (`ccrl_orch` vs fixed policy: -0.006 ± 0.006). Only the priority part,
  +0.011 ± 0.005, is something a fixed setting cannot do.
- Under strong changes (scenario events below) this does not change: layer 3
  matches the fixed policy, and re-exploration adds nothing, because layer 1
  re-learns through its value updates.

## Layer 3: operator intents (`ccrl_intent`, `ccrl_llm`)

`agents.intent` (or an `intent` scenario event) sets the operator's goal, one of
`config.INTENTS`: `balanced`, `xr`, `dt`, `ai`, `bg_sla`. Each run is scored with
`intent_qoe`, a per-class weighted QoE (`config.INTENT_UTILITY`; 0.8 on the
favoured class), and `bg_sla` also with `bg_sla_violation` (share of APs below
90 % background delivery).

Two levers serve intents, both through the validator:

- `set_class_policy` (aps, priority, shares): guaranteed shares of any class
  and the order spare capacity is handed out. Shares add up to at most 1, and
  every QoE class keeps at least `min_realtime_share` (default 0.05).
- `set_reward_weights`: the per-class weights of the layer-1 reward.

`ccrl_intent` looks the intent up in `agents.INTENT_POLICIES` at the start and
at every change, then runs the QoS orchestrator on top. Intents missing from the
table (`bg_sla`) fall back to `balanced`. Fixed baselines: `qos_mode = "static"`
with `static_policy_intent` (one table entry, never changed) or `static_policy`
(any policy). `ccrl_llm` gets the intent's text, the class state (shares,
scheduling order, delivery per class) and the same levers; it decides at step 1
and whenever the intent changes.

Results (`paper_v3_intent.json`, busy hour ×1.5, 16 APs, 200 realizations),
worst-user intent QoE, intent rules − intent-blind `ccrl_orch`: XR +0.045 ± 0.006,
balanced +0.010, DT +0.004, AI +0.006. No single fixed policy serves every
intent (the XR policy is the only good one for XR and costs 0.19 on DT). For
`bg_sla` the rules leave 2.2 % of APs below the SLA; a hand-made policy reaches
0.2 %. When the intent changes mid-run (`paper_v3_intent_change.json`) the rules
beat the best fixed policy by +0.040 ± 0.006 and `ccrl_orch` by +0.018 ± 0.005.
The rule table was tuned on seed 777, the sweeps use seed 100.

### Running the LLM layer on an open model (Qwen and others)

Two backends send the same prompts and JSON schema to a non-Claude model:

- `agents.llm_backend = "ollama"` (recommended for a local model): Ollama's own
  `/api/chat` at `agents.llm_base_url` (default `http://localhost:11434/v1`; the
  `/v1` is dropped). It asks for `agents.llm_num_ctx` tokens of context (default
  8192, so the ~2k-token prompt is never cut, and raises an error if the prompt
  fills the context), temperature 0, and turns thinking off (`agents.llm_think =
  false`; models without a thinking switch are retried without it).
- `agents.llm_backend = "openai_compatible"`: any OpenAI chat-completions server
  (vLLM, or the OpenAI API with `OPENAI_API_KEY`). It cannot set Ollama's context
  size or thinking, and the OpenAI API itself is untested: newer reasoning
  models may reject `max_tokens` or `temperature`.

`experiments/paper_v3_intent_qwen.json` and `paper_v3_intent_change_qwen.json` use
the `ollama` backend with `qwen2.5:7b`; change `agents.llm_model` in the file for
another model. Install Ollama from ollama.com, run `ollama pull <model>`, keep the
Ollama app running and run the sweep with `--workers 1` (Ollama answers one
request at a time). Answers are cached as for Claude; `agents.llm_timeout_s`
(default 600 s) allows for slow models.

## Scenario events

`SimConfig.events` (see `EventConfig`) change the network during a realization,
identically for every scheme: `traffic_scale` (a class's load ×`factor` at a
hotspot of APs), `foreign_aps` (an unmanaged neighbouring network switches on)
and `sta_move` (users move up to `distance_m` from their AP). Runs with events
also report `post_event_qoe`. Example: `experiments/paper_v2_dynamic.json`.

## Layer 3: orchestrator (`cfl_orch`)

Every `agents.orchestrator_interval_steps` it reads the network-level QoE of the
last window and issues **directives**:

- `set_fed_interval`: halve the interval when worst-user QoE is below
  `qoe_alarm_threshold` or has dropped by more than 0.05, and double it when
  QoE is healthy and stable.
- `boost_exploration`: give the worst APs below the threshold a higher
  epsilon for `exploration_boost_steps`, so they reconsider their policy.

Every directive goes through `DirectiveValidator`. It checks that it is a known
directive kind, that the interval is an integer within
`[min_fed_interval_steps, max_fed_interval_steps]`, that the AP ids are valid,
and that no more than half the APs are boosted at once. Applied and rejected
directives are counted in the audit.

The rule-based orchestrator is the baseline for the LLM orchestrator below, which
issues the same directive types through the same validator.

## Layer 3: LLM orchestrators (`cfl_llm`, `ccrl_llm`)

`ccrl_llm` is `ccrl` with Claude at layer 3, using the QoS orchestrator's levers
(`set_class_share`, `set_priority`, `boost_exploration`, `set_reward`) through the
same validator. Its report adds per-class worst-AP QoE, the best-effort shares per
AP and the coordination priority weights. With an LLM that issues no directive it
reproduces `ccrl` exactly (tested). This is the LLM arm of the ablation
**none (`ccrl`) vs fixed policy (`ccrl_bgfix`) vs rules (`ccrl_orch`) vs LLM
(`ccrl_llm`)**: `experiments/paper_v2_llm.json` (16 APs, 20 realizations, about
200 LLM calls for the LLM variant). In a sweep each chunk keeps its decisions in
`llm_cache/<label>_APs<N>_r<first>.jsonl`; replay with the same `--chunk`.

An answer that never matches the schema (`stop_reason: schema_enforcement_failed`)
is retried once, then counted in `llm_bad_responses` and no directive is applied.

The rest of this section describes `cfl_llm`, which is `cfl` with Claude at layer 3.

`cfl_llm` is `cfl` with Claude at layer 3 (`llm_orchestrator.py`). Layers 1 and 2
are identical to `cfl` and `cfl_orch`. With an LLM that issues no directives,
`cfl_llm` reproduces `cfl` exactly (tested). So the ablation **none vs rules
vs LLM** changes only the decision-maker.

Every `orchestrator_interval_steps` the orchestrator sends Claude:

- the operator's **intent** in plain language (`agents.operator_intent`), and
- a JSON **network report**: per-AP and per-class QoE over the last window, the
  worst APs, the current federation interval and reward mode, which APs are
  boosted, and its last three decisions with whether each was applied.

Claude answers in a fixed JSON schema (structured outputs): a short `analysis` (anomalies and their likely
causes) and a list of directives (`set_fed_interval`, `boost_exploration`,
`set_reward`). Each one goes through the same `DirectiveValidator` as the rules,
plus a privacy check: `set_reward = neighbour_min` is refused unless the policy
allows `qoe_summary` messages. The LLM never sets links. It runs about once per
second of simulated time, not every 10 ms.

### Running it

```bash
pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m agentic_wifi_sim run --preset multiclass_fl --aps 16 --realizations 20 \
    --schemes cfl cfl_orch cfl_llm
```

Settings (`agents.*`): `llm_model` (default `claude-opus-5-6`, which needs an
organization with 30-day data retention; use `claude-opus-5-5` under zero data retention), `llm_effort`
(default `medium`), `llm_max_tokens`, `operator_intent`, `llm_mode`, `llm_cache_path`.

### Reproducibility and cost

Every request and answer is appended to `llm_cache.jsonl` in the run directory,
keyed by a hash of the full request. That file is also the decision log.

- `llm_mode=cached` (default): a prompt seen before is answered from the cache.
  Re-running an experiment costs nothing and gives identical results.
- `llm_mode=replay`: cache only. It reproduces a published run offline and fails on
  any prompt that isn't in the cache.
- `llm_mode=live`: always call the API, for example to measure run-to-run variance of the LLM.

There are 10 calls per realization at the defaults (1000 steps, interval 100). Each call is a
small prompt of about 1–2k tokens. Check the cost of a short run before a full sweep:
`summary.csv` reports `mean_llm_calls` and `mean_llm_cache_hits`.
