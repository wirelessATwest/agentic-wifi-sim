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
| `poisson` | `rate_per_s`, `message_bits` | random independent messages |
| `periodic` | `period_s`, `message_bits`, optional `event_rate_per_s`, `event_bits` | digital-twin telemetry plus event-triggered state updates |
| `onoff` | `rate_mbps` (long-run mean), `mean_on_s`, `mean_off_s` | bursty sources |
| `lognormal` | `num_sources`, `iat_median_s`, `iat_sigma`, `message_bits` (median), `message_sigma` | LLM-agent requests from several users |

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

## Preset: `multiclass_config()`

XR and background keep the NESXR 2026 loads. Digital-twin and AI values were set
in December 2026 from the sources below. **Source** means the number is published.
**Derived** means it is computed from published numbers. **Assumption** means we
chose it, and it should be varied before a claim depends on it.

| Class | Arrival | Mean load | Share | Priority | Deadline | QoE (weight) |
|---|---|---|---|---|---|---|
| `xr` | constant 30 Mbps | 30 Mbps | 0.5 | 1 | none | `xr`, 25 Mbps / 20 ms (0.4) |
| `dt` | 410.5 kbit every 50 ms | 8.21 Mbps | 0.1 | 0 | 10 ms | `freshness`, AoI 200 ms (0.3) |
| `ai` | 20 agents, log-normal gaps and sizes | 0.54 Mbps | 0.2 | 2 | 100 ms | `deadline` (0.3) |
| `bg` | constant 10 Mbps | 10 Mbps | 0.2 | 3 | none | none |

Shares, priorities and QoE weights are assumptions for every class.

### Digital twin (`dt`)

Subtype: raw sensor streams that keep the twin of one physical object up to date.

| Parameter | Value | Status |
|---|---|---|
| Camera / radar / telemetry | 8 Mbps / 160 kbps / 50 kbps | Source: [1] Table 6.2-1, NOTE 2. Telemetry is given as "< 50 kbit/s"; we use the bound |
| Sensors per object, one object per AP | one of each | Assumption |
| Update interval | 50 ms | Assumption, inside the source range of 20 to 100 ms [1] |
| Update size | 410.5 kbit (51 kB) | Derived: rate x interval. Inside the 15 to 250 kB per 10 to 100 ms that [2] gives for video-operated mobile robots |
| Deadline | 10 ms | Source: upper end of the 1 to 10 ms end-to-end latency for real-time digital twins in [8] (tentative, in brackets there). We apply all of it to the AP queue. It equals one simulation step, so an update meets it only if it is delivered in the step it arrives |
| AoI target | 200 ms | Source: freshness bound used for a robot-arm twin in [3] |
| Event-triggered updates | none | No published event rate was found, so the old one was removed |

`DIGITAL_TWIN_LIDAR_CLASS` (preset `multiclass_fl_lidar`) adds one LiDAR at 35 Mbps [1],
for 43.21 Mbps in total, updated every 100 ms because [1] NOTE 3 assumes about 10 Hz
LiDAR sampling. It is a heavy-load stress case.

Cross-check: the 6G use-case study [8] covers real-time twins of industrial plants,
indoor and outdoor, and gives an uplink rate below 100 Mbps with video as the most demanding part.
Both profiles fit. That row gives no message size or update interval,
so those still rest on [1]. The cooperating-robots row of [8] (Table 14.2.6.4-1), which covers
digital-twin applications among others, lists a tentative interval of 10 ms or less. That is
faster than our 50 ms, so test shorter intervals too.

Caveat: the row used from [1] describes road-traffic twins. Our web search
in December 2026 did not turn up an indoor Wi-Fi digital-twin traffic model from
IEEE 802.11, 3GPP or ITU-T.

### AI service (`ai`)

Subtype: requests from LLM agents to a remote model. Every call re-sends the
accumulated context, so the request is large and the response small.

| Parameter | Value | Status |
|---|---|---|
| Request size, median | 121 KB (KB read as 1000 bytes) | Source: [4] |
| Request size, log-std | 0.1466 | Derived from the median and p90 (146 KB) in [4]. It gives p99 = 170 KB; [4] reports 168 KB |
| Gap between calls of one agent | log-normal, median 15.319 s, log-std 1.315 | Source: pooled fit in [4] |
| Agents per AP | 20 | Assumption, borrowed from the 20-student classroom case in [5] |
| Deadline | 100 ms | Assumption: no published radio-side deadline was found |

Caveats:

- [4] measures one platform and one client. Its log-normal is the best of three fits
  but still fails a goodness-of-fit test. Many of its requests sit at a
  serialization cap near 124 KB, so real requests may be larger.
- [4] and [6] are recent preprints; [6] reports draft 3GPP TR 26.870 values. Check for
  updated versions before publication.
- Cross-check: draft TR 26.870 V0.7.1 [9] measures about 172 kB of uplink per turn for a
  personal-assistant agent, for the same reason (the context is sent again each time).
  A turn can hold several calls, so this supports the order of magnitude only.
- Responses (median 1.4 KB in [4], about 1% of the volume) are not generated.
- Other AI services look very different. In the 3GPP SA4 testbed [6, 7] the uplink/downlink
  ratio runs from about 0.0001 (image generation) to about 300 (video understanding).
  Results for `ai` should be described as "LLM-agent requests", not "AI traffic".
- The mean load is low but arrives in 1 Mbit bursts. `ai_qoe` is 1 while the queue is
  empty, so it stays close to 1; use `ai_deadline_miss_ratio` to compare schemes.
  Raise `num_sources` to study more users.

### Direction

Both profiles are mainly uplink, but the simulator has one queue per class and no
uplink. The bits are therefore treated as load on the AP's shared airtime, served at
the AP's rate. Uplink contention and STA transmit power are not modelled.

### Sources

1. 3GPP TS 22.156 V19.1.0 (ETSI, January 2026), Table 6.2-1, "5G-enabled Traffic Flow
   Simulation and Situational Awareness". <https://www.etsi.org/deliver/etsi_ts/122100_122199/122156/19.01.00_60/ts_122156v190100p.pdf>
2. 3GPP TS 22.104 V18.4.0, Table 5.2-1, mobile robots. <https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/18.04.00_60/ts_122104v180400p.pdf>
3. L. Tian et al., "K-AoI", October 2026. <https://arxiv.org/pdf/2610.26201>
4. R. Li, "Agent Traffic as a 6G Workload", December 2026. <https://arxiv.org/html/2612.15561>
5. "IEEE 802.11bx - WLAN Intelligent Networking (WIN)", October 2026. <https://arxiv.org/html/2610.07900>
6. I. Bouazizi, "Characterizing AI Service Traffic for 6G", November 2026. <https://arxiv.org/html/2611.07250>
7. 5G-MAG 6G Testbed results. <https://www.5g-mag.com/testbeds/6g-testbed/results/>
8. 3GPP TR 22.870 V20.0.0 (March 2026), Table 14.2.6.2-1, "Real-Time Digital Twin". <https://www.3gpp.org/ftp/Specs/archive/22_series/22.870/22870-k00.zip>
9. 3GPP TR 26.870 V0.7.1 (draft), agentic scenario results. <https://www.3gpp.org/ftp/Specs/archive/26_series/26.870/26870-071.zip>

### Old placeholder numbers

The `paper_v1` sweep used illustrative values (`dt` 1.6 Mbps, `ai` 10 Mbps). They remain
as `multiclass_fl_placeholder` so that sweep can be reproduced. Do not use them in new
experiments, and do not compare results across the two sets.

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
