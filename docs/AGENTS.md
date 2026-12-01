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

## Layer 3: orchestrator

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

The rule-based orchestrator is the **baseline for step 4**. The LLM orchestrator will
issue the same directive types through the same validator, so the ablation
(LLM vs rules vs none) changes only the decision-maker.
