# Model reference (v0.1, NESXR 2026 baseline)

This is what the simulator models today, with units, and where it differs from
the NESXR 2026 code it was ported from. Anything not listed here is not modelled.

## Network

- `N` multi-link APs (ML-APs) placed uniformly at random in a 200 m x 200 m area.
  Each AP serves one multi-link STA placed 10 m away (+y). One STA per AP: this
  is **not** a multi-STA-per-AP model.
- Layouts come from `RandomState(seed)`, which draws 16 positions per realization.
  A network with `N` APs uses the first `N`. So realization `r` is the same
  placement for every scheme, and does not depend on how many realizations run.
- Received power: TMB indoor path loss,
  `PL[dB] = 54.12 + 10 * 2.06067 * log10(d) + 5.25 * 0.1467 * d`, with `Pt = 20 dBm`.
- Neighbourhood (for FRL): AP `j` is a neighbour of AP `i` when the power at AP `i`
  from AP `j` is at least `-82 dBm`. Every AP is its own neighbour.

## Links and rate

- `L = 2` links of `W = 40 MHz`. An action is a non-empty link subset, so there
  are `2^L - 1 = 3` actions.
- Links are assumed usable simultaneously (no shared-radio constraint).
- Rate (Mbps):
  `R_i = |l_i| * W * log2(1 + P_i / (N0 + I_i))`,
  `I_i = sum_{j != i} P(STA_i <- AP_j) * (l_i . l_j)`, powers in mW, `N0 = -96 dBm`.
- This is a Shannon-capacity abstraction. No contention, backoff, retransmissions,
  MCS/rate adaptation or aggregation overhead.
- **NESXR scaling (`radio.interference_scaling = "nesxr"`):** the NESXR 2026
  code (all four step functions, and its MATLAB origin) computes
  `P_i / (N0 + W * I_i)`: interference is multiplied by `W` in MHz but noise is
  not. `N0 = -96 dBm` is already about the thermal noise of a 40 MHz link, so the
  extra factor (+16 dB on interference) has no physical basis. The default is
  `"standard"`, `P_i / (N0 + I_i)`, also for foreign interference. The NESXR
  presets and `experiments/paper_v1.json`, `paper_v2*.json` pin `"nesxr"` so
  their logs and results reproduce. Decided with Rashid, 2026-12-29.

## Traffic and QoE (per AP, per 10 ms step)

This section is the default NESXR model (`traffic_model = "nesxr"`). For XR,
digital-twin, AI-service and background classes, see [TRAFFIC.md](TRAFFIC.md).

| Parameter | Value | Config field |
|---|---|---|
| Step duration | 10 ms | `traffic.step_duration_s` |
| XR arrival | 30 Mbps (constant) | `traffic.xr_arrival_mbps` |
| Background arrival | 10 Mbps (constant) | `traffic.bg_arrival_mbps` |
| Capacity share XR / BG | 0.7 / 0.3 | `traffic.xr_capacity_share`, `bg_capacity_share` |
| XR throughput target | 25 Mbps | `traffic.xr_target_throughput_mbps` |
| XR delay target | 20 ms | `traffic.xr_target_delay_s` |
| Delay cap | 1 s | `traffic.xr_delay_cap_s` |
| QoE weights alpha / beta | 0.6 / 0.4 | `traffic.qoe_throughput_weight`, `qoe_delay_weight` |

- Each queue is served up to its share of the AP's rate. Unused XR share is
  **not** given to background traffic, and vice versa.
- XR delay is a **proxy**: `backlog / XR service rate`, capped at 1 s. It is not a
  measured packet delay and does not include processing, transport or rendering.
- `QoE = 0.6 * min(thr / 25 Mbps, 1) + 0.4 * s`, with `s = 1` if `delay <= 20 ms`,
  else `exp(-(delay - 20 ms) / 20 ms)`. Range [0, 1].
- Bit conservation (`arrived = served + backlog`) is tracked per AP and reported
  as `max_conservation_error_bits` in every summary. Nothing is dropped.

## Schemes

| Scheme | Decision | Learns from |
|---|---|---|
| Fixed | all links, always | nothing |
| Random | uniform random non-empty subset each step | nothing |
| RL | epsilon-greedy, `eps = 1/sqrt(t)`, sample-average action values | own QoE |
| FRL (FeMLA) | same bandit | neighbourhood global metric (below) |

FRL global learning metric, built from each AP's local metric (LLM):

- `MINIMAX` (used in the paper): LLM = QoE, GLM = min over neighbourhood.
- `AVG_FAIR`: LLM = `max(delay - target, 0)^2`, GLM = mean, AP picks the lowest.
- `PROP_FAIR`: LLM = QoE, GLM = mean of `log(QoE)`.

Only these scalar metrics are exchanged. No model parameters, gradients or value
tables are aggregated, so in the design brief's terms this is **neighbour-cooperative
learning**, not parameter-based federated learning. The real federated
aggregation is planned for step 3.

## Differences from the NESXR 2026 code

1. **One traffic config for all schemes.** In the NESXR code, `run_frl.py` looked up
   `XR_ARRIVAL_BPS`, `BG_ARRIVAL_BPS` and `R_STAR_BPS`, which `config.py` did not
   define, so FRL silently ran with 8 Mbps XR, no background traffic and a 10 Mbps
   target. The other schemes used 30 Mbps, 10 Mbps and 25 Mbps. The FRL logs show
   this: XR throughput never exceeds 8.000 Mbps and QoE never exceeds 0.880.
   `run_rl.py` also fell back to 5 Mbps background instead of 10 Mbps. This has no
   effect on XR because the capacity shares are fixed. Here every scheme reads the same `SimConfig`.
   `config.nesxr26_frl_log_config()` reproduces the FRL log settings for comparison only.
2. **FRL exploration is seeded.** The NESXR FRL drew its explore/exploit coin from the
   unseeded global NumPy RNG, so its runs could not be repeated. Here FRL uses
   `RandomState(seed + realization)`, the same as RL.
3. **Uniform summaries.** Every scheme writes one summary row per realization.
   (The NESXR FRL summary was a single aggregate row.)
4. **Vectorised.** It runs about 5x faster than the original per-AP loops. The
   results for Fixed, Random and RL are unchanged. `tests/test_regression_nesxr26.py`
   checks them against the published logs.

## Reproducibility

Every run directory has `config.json` (the full config, including the seed) and
`manifest.json` (package version, git commit, Python/NumPy versions). With the same
config and code version, a run is bit-for-bit repeatable.
