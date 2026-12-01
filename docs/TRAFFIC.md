# Multi-class traffic model

Select it with `traffic_model = "multiclass"`, or start from
`config.multiclass_config()` / `--preset multiclass`. The NESXR XR + background
model is still the default (`traffic_model = "nesxr"`). Every published result
is unchanged.

## Classes

A class is a `ClassConfig`: how its traffic arrives, how much capacity it is
guaranteed, its scheduling priority, its deadline and how its QoE is scored.
Each AP has one FIFO queue per class.

| Arrival | Parameters | Use for |
|---|---|---|
| `constant` | `rate_mbps` | XR video, background |
| `poisson` | `rate_per_s`, `message_bits` | AI inference requests/results |
| `periodic` | `period_s`, `message_bits`, optional `event_rate_per_s`, `event_bits` | digital-twin telemetry plus event-triggered state updates |
| `onoff` | `rate_mbps` (long-run mean), `mean_on_s`, `mean_off_s` | bursty sources |

Arrivals come from a separate random stream seeded by `(seed, realization)`.
They never depend on link decisions, so **every scheme sees the same traffic
trace** (`tests/test_multiclass.py` checks this).

## Scheduler

1. Each class gets up to `capacity_share` x the AP's rate this step.
2. With `work_conserving = True`, capacity left unused (including any share
   not assigned to a class) goes to backlogged classes in `priority` order
   (lower number first). With `False`, unused capacity is wasted. That is the
   NESXR behaviour.
3. Service within a class is FIFO. A class with `deadline_s` and
   `drop_expired = True` drops messages once their deadline has passed.

Bits are conserved per AP and class: `arrived = served + backlog + dropped`.
Every run reports `max_conservation_error_bits`.

## Metrics

Per step and per AP (time-averaged into `results_APs{N}.npz`):

- `<class>_thr_mbps`: served throughput
- `<class>_delay_ms`: head-of-line (HOL) delay, the age of the oldest bit
  still waiting. Or the NESXR backlog/rate proxy if `delay_metric = "proxy"`.
- `<class>_qoe`: the class QoE score (below)
- `<class>_aoi_ms`: age of information (AoI) for `freshness` classes: time since the
  generation of the newest delivered update
- `qoe`: the AP's combined QoE, a `qoe_weight`-weighted mean of the class scores.
  This is the reward the RL and FRL agents learn from.

End of realization, per AP (`final_*` keys):

- `<class>_offered_mbps`, `<class>_delivered_mbps`, `<class>_dropped_mbit`
- `<class>_mean_msg_delay_ms`, `<class>_max_msg_delay_ms`: delivery delay
  per message. Each step's arrivals form one message, stamped at the start of the step, and
  service is spread evenly over the step. So a constant-rate class served in full
  shows about one step (10 ms) of delay. Treat this metric as having
  step-level resolution.
- `<class>_deadline_miss_ratio`: share of messages delivered late, dropped, or
  still waiting past their deadline

The network summary (`summary.csv`) adds mean and worst-user values of every
class metric, the 95th-percentile deadline-miss ratio, Jain's index of QoE,
proportional-fairness utility (mean log QoE) and QoE outage probability
(share of APs whose time-averaged QoE is below 0.5).

## QoE per class

`score(x, target) = 1` if `x <= target`, else `exp(-(x - target) / target)`.

| `qoe` | Score |
|---|---|
| `xr` | `w_thr * min(thr / target_thr, 1) + w_delay * score(delay, target_delay)`, the NESXR formula |
| `freshness` | `score(AoI, target_aoi)` |
| `deadline` | `score(HOL delay, deadline)` |
| `throughput` | `min(thr / target_thr, 1)` |
| `none` | not scored (background, learning/control overhead) |

The combined score is a weighted *mean*, so a high-volume class can't dominate it
just by carrying more bits. Only its weight counts.

## Preset: `multiclass_config()`. PLACEHOLDER numbers

These values are **illustrative**. They are chosen to exercise the model, not
measured. Replace them with measured or published traces before making
claims about digital-twin or AI traffic.

| Class | Arrival | Mean load | Share | Priority | Deadline | QoE (weight) |
|---|---|---|---|---|---|---|
| `xr` | constant 30 Mbps | 30 Mbps | 0.5 | 1 | none | `xr`, 25 Mbps / 20 ms (0.4) |
| `dt` | 40 kbit every 50 ms + 400 kbit events at 2/s | 1.6 Mbps | 0.1 | 0 | 50 ms | `freshness`, AoI 100 ms (0.3) |
| `ai` | Poisson 5 requests/s x 2 Mbit | 10 Mbps | 0.2 | 2 | 100 ms | `deadline` (0.3) |
| `bg` | constant 10 Mbps | 10 Mbps | 0.2 | 3 | none | none |

Work-conserving scheduler. The NESXR model expressed in this engine is
`nesxr_as_multiclass_config()`. It reproduces the NESXR results bit for bit
(`test_nesxr_model_is_reproduced_exactly_by_multiclass_engine`).

## Not modelled yet

- Uplink vs downlink. Everything is AP-to-STA. AI request/response asymmetry
  needs an uplink direction.
- Federated-learning overhead. The fields exist (`is_overhead`, `qoe = "none"`),
  but no preset adds it. Step 3 will tie it to actual aggregation rounds,
  so only federated schemes pay for it.
- Processing, transport or rendering delay. Jitter below step resolution.
- Multiple STAs per AP.
