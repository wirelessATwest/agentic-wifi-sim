"""Summary metrics computed from per-AP, time-averaged results."""

from __future__ import annotations

import numpy as np

from .runner import RunResult


def jain_index(x: np.ndarray) -> float:
    """Jain's fairness index of a 1-D array (0 when all values are zero)."""
    x = np.asarray(x, dtype=float)
    denom = x.size * np.sum(x * x)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x) ** 2 / denom)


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
    return rows


def overall_summary(res: RunResult) -> dict[str, float]:
    """Network-level numbers as reported in the paper.

    Means average over APs, then realizations. Worst-user values take the
    worst AP per realization, then average (and 5th percentile) over realizations.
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
        "max_conservation_error_bits": res.max_conservation_error_bits,
        "wall_time_s": res.wall_time_s,
    }
