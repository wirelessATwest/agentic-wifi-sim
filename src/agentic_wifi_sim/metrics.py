"""Summary metrics computed from per-AP, time-averaged results."""

from __future__ import annotations

import numpy as np

from .config import BG_SLA_DELIVERY
from .runner import RunResult


def jain_index(x: np.ndarray) -> float:
    """Jain's fairness index of a 1-D array (0 when all values are zero)."""
    x = np.asarray(x, dtype=float)
    denom = x.size * np.sum(x * x)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x) ** 2 / denom)


def _nanmean(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def proportional_fairness(x: np.ndarray, floor: float = 1e-6) -> float:
    """Mean of log(x), the proportional-fairness utility per user."""
    return float(np.mean(np.log(np.maximum(np.asarray(x, dtype=float), floor))))


QOE_OUTAGE_THRESHOLD = 0.5


def _class_keys(res: RunResult) -> tuple[list[str], list[str]]:
    """Per-class series (``<class>_qoe``, ``<class>_aoi_ms``) and end-of-run stats."""
    series = sorted(k for k in res.per_ap_mean if not k.startswith("final_")
                    and (k.endswith("_qoe") or k.endswith("_aoi_ms")))
    finals = sorted(k for k in res.per_ap_mean if k.startswith("final_")
                    and (k.endswith("_deadline_miss_ratio") or k.endswith("_delivered_mbps")
                         or k.endswith("_mean_msg_delay_ms")))
    return series, finals


def per_realization_summary(res: RunResult) -> list[dict[str, float]]:
    """One row per realization, same columns as the NESXR summary CSVs."""
    thr = res.per_ap_mean["xr_throughput_mbps"]
    dly = res.per_ap_mean["xr_delay_ms"]
    qoe = res.per_ap_mean["qoe"]
    rate = res.per_ap_mean["rate_mbps"]
    rows = []
    for k, r in enumerate(res.realizations):
        rows.append(
            {
                "realization": r,
                "worst_thr_Mbps": float(thr[k].min()),
                "worst_delay_ms": float(dly[k].max()),
                "jain_thr": jain_index(thr[k]),
                "avg_qoe": float(qoe[k].mean()),
                "worst_qoe": float(qoe[k].min()),
                "mean_rate_Mbps": float(rate[k].mean()),
            }
        )
        series, finals = _class_keys(res)
        for key in series:
            v = res.per_ap_mean[key][k]
            rows[-1][f"avg_{key}"] = float(v.mean())
            rows[-1][f"worst_{key}"] = float(v.max() if key.endswith("_aoi_ms") else v.min())
        for key in finals:
            rows[-1][f"avg_{key[len('final_'):]}"] = _nanmean(res.per_ap_mean[key][k])
        if "bg_delivery_ratio" in res.per_ap_mean:
            v = res.per_ap_mean["bg_delivery_ratio"][k]
            rows[-1]["worst_bg_delivery_ratio"] = float(v.min())
            rows[-1]["bg_sla_violation"] = float(np.mean(v < BG_SLA_DELIVERY))
    return rows


def overall_summary(res: RunResult) -> dict[str, float]:
    """Network-level numbers as reported in the paper.

    Means average over APs, then realizations. Worst-user values take the
    worst AP per realization, then average (and 5th percentile) over realizations.
    QoE outage probability is the share of (AP, realization) pairs whose
    time-averaged QoE is below ``QOE_OUTAGE_THRESHOLD``.
    """
    m = res.per_ap_mean
    worst_qoe = m["qoe"].min(axis=1)
    worst_thr = m["xr_throughput_mbps"].min(axis=1)
    worst_dly = m["xr_delay_ms"].max(axis=1)
    return {
        "scheme": res.scheme,
        "num_aps": res.config.num_aps,
        "realizations": len(res.realizations),
        "mean_rate_Mbps": float(m["rate_mbps"].mean()),
        "mean_xr_thr_Mbps": float(m["xr_throughput_mbps"].mean()),
        "mean_xr_delay_ms": float(m["xr_delay_ms"].mean()),
        "mean_qoe": float(m["qoe"].mean()),
        "mean_worst_qoe": float(worst_qoe.mean()),
        "p5_worst_qoe": float(np.percentile(worst_qoe, 5)),
        "mean_worst_thr_Mbps": float(worst_thr.mean()),
        "mean_worst_delay_ms": float(worst_dly.mean()),
        "mean_jain_thr": float(np.mean([jain_index(x) for x in m["xr_throughput_mbps"]])),
        "mean_jain_qoe": float(np.mean([jain_index(x) for x in m["qoe"]])),
        "mean_propfair_qoe": float(np.mean([proportional_fairness(x) for x in m["qoe"]])),
        "qoe_outage_prob": float(np.mean(m["qoe"] < QOE_OUTAGE_THRESHOLD)),
        **_class_summary(res),
        **{f"mean_{k}": float(np.mean(v)) for k, v in res.audit.items()},
        "max_conservation_error_bits": res.max_conservation_error_bits,
        "wall_time_s": res.wall_time_s,
    }


def _class_summary(res: RunResult) -> dict[str, float]:
    """Mean and worst-user values of each per-class metric (multi-class runs)."""
    out: dict[str, float] = {}
    series, finals = _class_keys(res)
    for key in series:
        v = res.per_ap_mean[key]
        worst = v.max(axis=1) if key.endswith("_aoi_ms") else v.min(axis=1)
        out[f"mean_{key}"] = float(v.mean())
        out[f"mean_worst_{key}"] = float(worst.mean())
    for key in finals:
        name = key[len("final_"):]
        v = res.per_ap_mean[key]
        out[f"mean_{name}"] = _nanmean(v)
        if name.endswith("_deadline_miss_ratio"):
            out[f"p95_{name}"] = float(np.nanpercentile(v, 95)) if np.isfinite(v).any() else float("nan")
    if "bg_delivery_ratio" in res.per_ap_mean:
        v = res.per_ap_mean["bg_delivery_ratio"]
        out["mean_worst_bg_delivery_ratio"] = float(v.min(axis=1).mean())
        # share of APs (over all realizations) whose background delivery misses the SLA
        out["bg_sla_violation"] = float(np.mean(v < BG_SLA_DELIVERY))
    return out
