"""Saving results: native format plus NESXR-compatible text files.

Native layout of one run directory::

    runs/<name>/
      config.json                   full SimConfig snapshot (incl. seed)
      manifest.json                 package version, git commit, time, schemes
      <scheme>/results_APs{N}.npz   per-AP means (and traces if kept)
      <scheme>/summary_APs{N}.csv   one row per realization
      summary.csv                   one row per (scheme, N)

``write_legacy`` additionally writes the ``acc*``/``cdf*`` text files with the
NESXR file names so the existing ``figures.py`` can read them.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .config import FairStrategy, SimConfig
from .metrics import overall_summary, per_realization_summary
from .runner import RunResult


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def write_manifest(out_dir: Path, cfg: SimConfig, schemes: list[str], ap_counts: list[int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")
    manifest = {
        "package_version": __version__,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "schemes": schemes,
        "ap_counts": ap_counts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def save_result(out_dir: Path, res: RunResult) -> dict[str, float]:
    n = res.config.num_aps
    d = out_dir / res.scheme
    d.mkdir(parents=True, exist_ok=True)
    arrays = {f"mean_{m}": v for m, v in res.per_ap_mean.items()}
    if res.traces is not None:
        arrays.update({f"trace_{m}": v for m, v in res.traces.items()})
    np.savez_compressed(d / f"results_APs{n}.npz", realizations=np.array(res.realizations), **arrays)
    rows = per_realization_summary(res)
    with open(d / f"summary_APs{n}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return overall_summary(res)


def write_overall_summary(out_dir: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ---- NESXR-compatible text output ------------------------------------------

_LEGACY_TAG = {"fixed": "Fixed", "random": "Rand", "rl": "Rl", "frl": "Frl"}
_LEGACY_RATE = {
    "fixed": "accfixedMLOdataSetAPs{n}.txt",
    "random": "accRandMLOdataSetAPs{n}.txt",
    "rl": "accRlMLOdataSetAPs{n}.txt",
}
_FRL_RATE_PREFIX = {
    FairStrategy.MINIMAX: "MiniMax",
    FairStrategy.AVG_FAIR: "AvgFair",
    FairStrategy.PROP_FAIR: "PropFair",
}
_LEGACY_METRIC = {"xr_throughput_mbps": "XRThr", "xr_delay_ms": "XRDelay", "qoe": "QoE"}


def _legacy_rate_names(res: RunResult) -> tuple[str, str]:
    n = res.config.num_aps
    if res.scheme == "frl":
        p = _FRL_RATE_PREFIX[FairStrategy(res.config.learning.fair_strategy)]
        return f"acc{p}FrlMLOdataSetAPs{n}.txt", f"cdf{p}FrlMLOdataSetAPs{n}.txt"
    acc = _LEGACY_RATE[res.scheme].format(n=n)
    cdf = f"cdf{_LEGACY_TAG[res.scheme]}MLOdataSetAPs{n}.txt"
    return acc, cdf


def _traces_to_cdf_matrix(trace: np.ndarray) -> np.ndarray:
    """(R, T, N) -> (T, R*N), the NESXR ``cdf*`` layout."""
    R, T, N = trace.shape
    return np.transpose(trace, (1, 0, 2)).reshape(T, R * N)


def write_legacy(out_dir: Path, res: RunResult) -> None:
    """Write acc*/cdf* text files with the NESXR names (cdf* only if traces kept).

    Only the four NESXR schemes have legacy names; other schemes are skipped.
    """
    if res.scheme not in _LEGACY_TAG:
        return
    d = out_dir / res.scheme
    d.mkdir(parents=True, exist_ok=True)
    n = res.config.num_aps
    tag = _LEGACY_TAG[res.scheme]
    acc_rate, cdf_rate = _legacy_rate_names(res)

    def save(name: str, arr: np.ndarray) -> None:
        np.savetxt(os.path.join(d, name), arr, fmt="%.6f")

    save(acc_rate, res.per_ap_mean["rate_mbps"])
    for m, suffix in _LEGACY_METRIC.items():
        save(f"acc{tag}{suffix}_APs{n}.txt", res.per_ap_mean[m])
    if res.traces is not None:
        save(cdf_rate, _traces_to_cdf_matrix(res.traces["rate_mbps"]))
        for m, suffix in _LEGACY_METRIC.items():
            save(f"cdf{tag}{suffix}_APs{n}.txt", _traces_to_cdf_matrix(res.traces[m]))
