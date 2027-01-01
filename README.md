# agentic-wifi-sim

A Python simulator for **agentic AI in dense multi-AP Wi-Fi**. Traffic-aware AP agents
choose multi-link configurations, coordinate with neighbours, and are steered by
a higher-level orchestrator.

The first version is a clean port of the NESXR 2026 FeMLA simulation (Fixed,
Random, RL and FRL multi-link aggregation with an XR QoE model). It reproduces
the published Fixed, Random and RL results. See [docs/ROADMAP.md](docs/ROADMAP.md)
for where it is going, [docs/MODEL.md](docs/MODEL.md) for exactly what is modelled,
[docs/TRAFFIC.md](docs/TRAFFIC.md) for the multi-class traffic model and
[docs/AGENTS.md](docs/AGENTS.md) for the agent layers.

## Install

```bash
pip install -e ".[dev]"
```

Needs Python 3.10+ and NumPy. The LLM orchestrator also needs `pip install -e ".[llm]"`
and Claude API credentials (see [docs/AGENTS.md](docs/AGENTS.md)).

## Run

```bash
# smoke run: 16 APs, 5 realizations, all four schemes (a few seconds)
python -m agentic_wifi_sim run --aps 16 --realizations 5

# the full NESXR 2026 sweep (2-16 APs, 500 realizations x 1000 steps)
python -m agentic_wifi_sim run --legacy-txt

# multi-class traffic: XR, digital twin, AI service, background
python -m agentic_wifi_sim run --preset multiclass --aps 16 --realizations 20

# layered agents: contextual RL, + federated averaging, + rule-based orchestrator
python -m agentic_wifi_sim run --preset multiclass_fl --aps 16 --realizations 20 \
    --schemes rl frl crl cfl cfl_orch

# change any parameter
python -m agentic_wifi_sim run --aps 8 --set traffic.xr_arrival_mbps=20 --set learning.fair_strategy=3

# paper experiments: all variants x 2-16 APs on every core, then the figures
pip install -e ".[plot]"
python -m agentic_wifi_sim sweep experiments/paper_v1.json
python -m agentic_wifi_sim sweep experiments/paper_v1.json --realizations 10 --steps 300   # quick check
python -m agentic_wifi_sim figures runs/paper_v1_<timestamp>                              # redraw
```

An experiment file (`experiments/*.json`) lists *variants*: a label, a scheme and
config overrides (for example `crl` with `agents.reward=neighbour_min`). Every
variant sees the same layouts, traffic traces and seeds. The sweep splits the
realizations into chunks across processes and gives the same numbers as a serial
run. It writes the usual per-variant files plus `experiment.json`, a
`config_APs{N}.json` per variant, and `figures/` (PNG and PDF): mean and
worst-user QoE, outage, Jain's index, XR delay, digital-twin AoI, AI deadline
misses and coordination bytes vs. number of APs; the CDF of worst-user QoE and the
per-class worst-user QoE at the largest network.

- `paper_v1.json`: multi-class traffic with FL overhead; Fixed, Random, RL, FRL,
  CRL (local and neighbour-min reward), CFL and CFL + rule-based L3. No LLM.
- `paper_v2.json`: adds the layer-2 link coordination (`ccrl`), the QoS
  orchestrator (`ccrl_orch`), the fixed-policy baseline and FRL/CRL on the same
  wider neighbour graph. `paper_v2_dynamic.json`: the same under users moving and
  a neighbouring network switching on.
- `nesxr_v1.json`: the NESXR 2026 XR + background setting, for continuity with
  the published paper.

Each run writes to `runs/run_<timestamp>/`:

- `config.json`, `manifest.json`: the full configuration, seed and code version
- `<scheme>/results_APs{N}.npz`: per-AP time-averaged throughput, delay, QoE and rate
  (plus per-step traces with `--traces`)
- `<scheme>/summary_APs{N}.csv`: one row per realization (worst-user throughput,
  delay and QoE, Jain's index, mean QoE)
- `summary.csv`: one row per scheme and network size
- with `--legacy-txt`: the NESXR `acc*`/`cdf*` text files, so existing plotting
  scripts keep working (`cdf*` needs `--traces`)

From Python:

```python
from agentic_wifi_sim import SimConfig, run_scheme
from agentic_wifi_sim.metrics import overall_summary

cfg = SimConfig(num_aps=16, num_realizations=20)
res = run_scheme("frl", cfg)
print(overall_summary(res))
```

## Layout

```
src/agentic_wifi_sim/
  config.py     all parameters, with units in the names (one config for all schemes)
  topology.py   AP/STA placement, path loss, neighbour graph
  phy.py        multi-link Shannon-rate abstraction, action set
  traffic.py    NESXR XR/background queues, delay proxy, QoE
  multiclass.py multi-class arrivals, scheduler, FIFO queues, AoI, deadlines, per-class QoE
  schemes.py    Fixed, Random, RL, FRL behind one select/learn interface
  agents.py     L1 contextual AP agents, FedAvg (cfl), link coordination (ccrl), rule-based and QoS L3 orchestrators
  llm_orchestrator.py  L3 LLM orchestrator (cfl_llm): structured directives, validator, cache/replay
  coordination.py  L2 message bus: privacy policy, neighbour-only delivery, audit log
  runner.py     realization loop
  metrics.py    worst-user, fairness and summary metrics
  io.py         run directories, config snapshots, NESXR-compatible output
  sweep.py      parallel experiment sweeps (experiments/*.json)
  figures.py    paper figures from a sweep directory
  cli.py        command line
experiments/    experiment definitions for the paper
tests/          unit tests, CLI smoke test, NESXR 2026 regression
```

## Tests

```bash
pytest            # everything, about 20 s
pytest -m "not slow"
```

## Modelling limits

This is a system-level abstraction, not an IEEE 802.11 MAC/PHY simulator. Rates
come from Shannon capacity with overlap-weighted interference. XR delay is a queue
backlog proxy, not a measured packet delay. There is one STA per AP. See
[docs/MODEL.md](docs/MODEL.md).

## Funding

Developed as part of research funded by the European Union's Horizon 2020 research
and innovation programme under the Marie Skłodowska-Curie grant agreement No 945380.

## Figures and results of a run

```bash
python plot_results.py                    # the newest folder in runs/
python plot_results.py runs/<run folder>  # a given run
```

Writes the figures to `<run folder>/figures` and prints a results table, also saved as
`<run folder>/results_table.csv`.
