# Roadmap

Goal: a reusable simulator for **agentic, multi-layer AI in multi-AP Wi-Fi**, and
the experiments for a paper built on it.

## Architecture: three layers of agents, each working at its own speed

| Layer | Who | Timescale | Decides | How |
|---|---|---|---|---|
| L1 | AP agent (one per AP) | every step (10 ms) | link subset, per-class priorities | RL / bandits, constrained |
| L2 | coordination agents (neighbour clusters) | seconds | what to share, federated aggregation, conflict resolution | message bus, privacy policy, FedAvg-style aggregation |
| L3 | orchestrator | minutes / on events | objectives, reward weights, fairness mode, federation interval, strategy choice; anomaly diagnosis | rule-based baseline, then LLM through validated tool calls |

### Why an LLM, and only at L3

An LLM is too slow and too unpredictable for per-step radio control, and RL already
does that job well. It is useful where the inputs are messy and loosely structured:

- turning operator intents ("XR in room B is critical, keep the digital-twin data fresh")
  into constraints and reward weights for L1/L2;
- reasoning across logs from different layers to explain *why* QoE dropped (an
  interference change, a traffic burst, a federation that stalled);
- choosing among approved strategies when traffic or topology changes in ways
  nobody tuned for.

Every L3 action goes through a validator. LLM runs can be cached or replayed so
experiments stay reproducible. The paper claim is tested by ablation:
**LLM orchestrator vs. rule-based orchestrator vs. none, with L1 and L2 held fixed.**

## Steps

1. **New repo and ported core** *(done, PR #1)*. Clean package, one shared config with
   units, seeded runs, Fixed/Random/RL/FRL, tests, regression against the
   NESXR 2026 logs.
2. **Traffic-aware environment** *(done, PR #2, see [TRAFFIC.md](TRAFFIC.md))*. XR, digital-twin, AI-service and background traffic;
   per-class queues with conservation checks; per-class QoE;
   AoI for digital-twin updates; deadline misses; fairness metrics. (FL overhead
   traffic moves to step 3, tied to real aggregation rounds.)
3. **Layers 1 and 2** *(done, PR #3, see [AGENTS.md](AGENTS.md))*. AP-agent interface; neighbour message bus with privacy
   policy and audit log; real federated aggregation of model parameters; rule-based L3.
4. **LLM orchestrator and evaluation** *(orchestrator: PR #4, see [AGENTS.md](AGENTS.md); sweeps and figures without the LLM: PR #5, `experiments/`)*. L3 LLM through validated tool calls, with
   cache/replay; ablation sweeps; paper figures. The LLM arm of the ablation
   runs later, once an API key is set up (likely on a local machine).

Later: privacy mechanisms (secure aggregation, differential privacy) as separately
testable features, multiple STAs per AP, and a richer MAC model.
